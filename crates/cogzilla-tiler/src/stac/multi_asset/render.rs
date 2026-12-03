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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ortho::OrthoOptions;
    use crate::stac::multi_asset::le_bytes_to_f32_vec;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        ColorFormula, DemAlgorithm, LuptonParams, OutputFormat, PansharpenParams, ResampleMode,
        SpeckleAlgorithm, SpectralExpr,
    };
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::{ComplexMode, SampleType};
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_zonal::PolygonMask;

    fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h) as usize * band_vals.len() * 4);
        for &val in band_vals {
            for _ in 0..(w * h) {
                raw.extend_from_slice(&val.to_le_bytes());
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

    fn make_fn_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        bands: &[&dyn Fn(u32, u32) -> f32],
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h) as usize * bands.len() * 4);
        for f in bands {
            for y in 0..h {
                for x in 0..w {
                    raw.extend_from_slice(&f(x, y).to_le_bytes());
                }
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
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    /// Build a minimal uncompressed georeferenced TIFF (EPSG:4326) with arbitrary
    /// sample format, bits-per-sample, band count, and optional `GDAL_METADATA` XML.
    fn make_raw_tiff(
        dims: (u32, u32),
        bbox: [f64; 4],
        bands: u16,
        bps: u16,
        sample_format: u16,
        pixel_bytes: &[u8],
        gdal_metadata_xml: Option<&str>,
    ) -> Vec<u8> {
        let (w, h) = dims;
        const TYPE_SHORT: u16 = 3;
        const TYPE_LONG: u16 = 4;
        const TYPE_ASCII: u16 = 2;
        const TYPE_DOUBLE: u16 = 12;

        let mut entries: Vec<(u16, u16, u32, u32)> = Vec::new();
        let n_entries: u16 = 14 + u16::from(gdal_metadata_xml.is_some());
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();

        let data_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(pixel_bytes);

        let bps_val_or_off = match bands {
            1 => u32::from(bps),
            2 => u32::from(bps) | (u32::from(bps) << 16),
            _ => {
                let off = (ifd_end + extra.len()) as u32;
                for _ in 0..bands {
                    extra.extend_from_slice(&bps.to_le_bytes());
                }
                off
            }
        };

        let sf_val_or_off = match bands {
            1 => u32::from(sample_format),
            2 => u32::from(sample_format) | (u32::from(sample_format) << 16),
            _ => {
                let off = (ifd_end + extra.len()) as u32;
                for _ in 0..bands {
                    extra.extend_from_slice(&sample_format.to_le_bytes());
                }
                off
            }
        };

        let dx = (bbox[2] - bbox[0]) / f64::from(w);
        let dy = (bbox[3] - bbox[1]) / f64::from(h);
        let scale_off = (ifd_end + extra.len()) as u32;
        for v in [dx, dy, 0.0f64] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let tie_off = (ifd_end + extra.len()) as u32;
        for v in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gkd_off = (ifd_end + extra.len()) as u32;
        for v in [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326] {
            extra.extend_from_slice(&v.to_le_bytes());
        }

        if let Some(xml) = gdal_metadata_xml {
            let xml_off = (ifd_end + extra.len()) as u32;
            extra.extend_from_slice(xml.as_bytes());
            extra.push(0);
            entries.push((42112, TYPE_ASCII, (xml.len() + 1) as u32, xml_off));
        }

        entries.extend([
            (256, TYPE_LONG, 1, w),
            (257, TYPE_LONG, 1, h),
            (258, TYPE_SHORT, u32::from(bands), bps_val_or_off),
            (259, TYPE_SHORT, 1, 1), // uncompressed
            (262, TYPE_SHORT, 1, 1), // MinIsBlack
            (273, TYPE_LONG, 1, data_off),
            (277, TYPE_SHORT, 1, u32::from(bands)),
            (278, TYPE_LONG, 1, h),
            (279, TYPE_LONG, 1, pixel_bytes.len() as u32),
            (284, TYPE_SHORT, 1, 1), // chunky
            (339, TYPE_SHORT, u32::from(bands), sf_val_or_off),
            (33550, TYPE_DOUBLE, 3, scale_off),
            (33922, TYPE_DOUBLE, 6, tie_off),
            (34735, TYPE_SHORT, 12, gkd_off),
        ]);
        entries.sort_by_key(|e| e.0);

        let mut tiff = Vec::with_capacity(ifd_end + extra.len());
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&typ.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&extra);
        tiff
    }

    fn make_f64_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        val: f64,
        gdal_metadata_xml: Option<&str>,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h) as usize * 8);
        for _ in 0..(w * h) {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        make_raw_tiff((w, h), bbox, 1, 64, 3, &raw, gdal_metadata_xml)
    }

    fn make_cfloat32_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        band_vals: &[(f32, f32)],
    ) -> Vec<u8> {
        let bands = band_vals.len() as u16;
        let mut raw = Vec::with_capacity((w * h) as usize * band_vals.len() * 8);
        for _ in 0..(w * h) {
            for &(re, im) in band_vals {
                raw.extend_from_slice(&re.to_le_bytes());
                raw.extend_from_slice(&im.to_le_bytes());
            }
        }
        make_raw_tiff((w, h), bbox, bands, 64, 6, &raw, None)
    }

    #[cfg(feature = "zarr")]
    fn insert_zarr_v2_4x4(store: &MemoryByteStore, base: &str, bounds: [f64; 4], values: &[f32; 16]) {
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
                "elev/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "elev/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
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
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(format!("{base}/x/0"), xs);
        store.insert(format!("{base}/y/0"), ys);
        store.insert(format!("{base}/elev/0.0"), data);
    }

    fn base_req<'a>(
        bbox: [f64; 4],
        dst_crs: &'a CrsModel,
        w: u32,
        h: u32,
        style: &'a RenderStyle,
        ortho: &'a OrthoOptions,
    ) -> BboxRenderRequest<'a> {
        BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview: false,
            width: w,
            height: h,
            poly_mask: None,
            style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: false,
            ortho,
        }
    }

    /// Parse `(width, height, color_type)` from a PNG IHDR chunk.
    fn png_ihdr_info(bytes: &[u8]) -> (u32, u32, u8) {
        assert!(bytes.len() >= 26, "PNG too short: {} bytes", bytes.len());
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
        assert_eq!(&bytes[12..16], b"IHDR", "missing IHDR chunk");
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let color_type = bytes[25];
        (w, h, color_type)
    }

    fn rect_poly_mask(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> PolygonMask {
        let gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y], [min_x, min_y]]]
        });
        PolygonMask::from_geojson(&gj).unwrap().0
    }

    #[tokio::test]
    async fn render_multi_asset_bbox_with_ortho_band_selection_formats_and_errors() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://c1.tif", make_const_cog_bytes(8, 8, bounds, &[10.0, 50.0]));
        store.insert("mem://c2.tif", make_const_cog_bytes(4, 4, bounds, &[20.0, 80.0]));
        store.insert("mem://c3.tif", make_const_cog_bytes(4, 4, bounds, &[30.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cogs = vec![
            ctx.open_cog("mem://c1.tif").await.unwrap(),
            ctx.open_cog("mem://c2.tif").await.unwrap(),
            ctx.open_cog("mem://c3.tif").await.unwrap(),
        ];
        let ortho = OrthoOptions::default();

        // RGB selecting band 2 of c1 (50), band 2 of c2 (80), band 1 of c3 (30)
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let req = base_req(bounds, &CrsModel::Geographic, 4, 4, &rgb, &ortho);
        let raw = render_multi_asset_bbox_with_ortho(&ctx, &cogs, &[2, 2, 1], &req)
            .await
            .unwrap();
        let vals = le_bytes_to_f32_vec(&raw, 48);
        assert!(vals[0..16].iter().all(|&v| (v - 50.0).abs() < 1e-4));
        assert!(vals[16..32].iter().all(|&v| (v - 80.0).abs() < 1e-4));
        assert!(vals[32..48].iter().all(|&v| (v - 30.0).abs() < 1e-4));

        // PNG output
        let png = render_multi_asset_bbox_with_ortho(
            &ctx,
            &cogs,
            &[2, 2, 1],
            &BboxRenderRequest { format: OutputFormat::Png, ..req },
        )
        .await
        .unwrap();
        let (pw, ph, _) = png_ihdr_info(&png);
        assert_eq!((pw, ph), (4, 4));

        // JPEG output
        let jpeg = render_multi_asset_bbox_with_ortho(
            &ctx,
            &cogs,
            &[2, 2, 1],
            &BboxRenderRequest { format: OutputFormat::Jpeg { quality: 85 }, ..req },
        )
        .await
        .unwrap();
        assert!(jpeg.len() > 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8, "expected JPEG SOI");

        // Out-of-range band errors with BadRequest
        let bad_style = RenderStyle::SingleBand {
            band_1based: 5,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let err = render_multi_asset_bbox_with_ortho(
            &ctx,
            &cogs,
            &[1, 1, 1],
            &BboxRenderRequest { style: &bad_style, ..req },
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "expected BadRequest, got {err:?}");
    }

    #[tokio::test]
    async fn render_mixed_raster_dimension_clamping_poly_budget_and_validation_errors() {
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert("mem://a1.tif", make_const_cog_bytes(4, 4, bounds, &[42.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(ctx.open_cog("mem://a1.tif").await.unwrap())];
        let ortho = OrthoOptions::default();
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };

        // 0x0 clamps to 1x1
        let req_zero = base_req(bounds, &CrsModel::Geographic, 0, 0, &style, &ortho);
        let raw_1x1 = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req_zero, None)
            .await
            .unwrap();
        assert_eq!(raw_1x1.len(), 4);
        let v = le_bytes_to_f32_vec(&raw_1x1, 1)[0];
        assert!((v - 42.0).abs() < 1e-4);

        // PolygonMask exceeding work budget -> PayloadTooLarge
        let mut ring = Vec::with_capacity(201);
        for i in 0..200 {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / 200.0;
            ring.push(serde_json::json!([2.0 + theta.cos(), 2.0 + theta.sin()]));
        }
        ring.push(ring[0].clone());
        let big_gj = serde_json::json!({ "type": "Polygon", "coordinates": [ring] });
        let (big_pm, _) = PolygonMask::from_geojson(&big_gj).unwrap();
        let req_budget = BboxRenderRequest {
            width: 2048,
            height: 1024,
            poly_mask: Some(&big_pm),
            ..req_zero
        };
        let err_budget = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req_budget, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err_budget, TilerError::PayloadTooLarge(_)),
            "expected PayloadTooLarge for excessive polygon work budget, got {err_budget:?}"
        );

        // Empty assets slice (both native_preview false & true) -> BadRequest
        let empty: Vec<StacRasterAsset<MemoryByteStore>> = Vec::new();
        for native_preview in [false, true] {
            let err_empty = render_mixed_raster_bbox_with_ortho(
                &ctx,
                &empty,
                &BboxRenderRequest { width: 4, height: 4, native_preview, ..req_zero },
                None,
            )
            .await
            .unwrap_err();
            assert!(matches!(err_empty, TilerError::BadRequest(_)));
        }

        // Band 0 and band > len -> BadRequest
        for bad_b in [0u16, 2u16] {
            let bad_style = RenderStyle::SingleBand {
                band_1based: bad_b,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            };
            let err = render_mixed_raster_bbox_with_ortho(
                &ctx,
                &assets,
                &BboxRenderRequest { width: 4, height: 4, style: &bad_style, ..req_zero },
                None,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)));
        }
    }

    #[tokio::test]
    async fn render_mixed_raster_all_cog_dem_and_exact_f64_fast_paths() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        // Band 1 is flat (0.0), Band 2 is sloped elevation (100*x + 50*y)
        let flat = |_x: u32, _y: u32| 0.0f32;
        let ramp = |x: u32, y: u32| (x as f32) * 100.0 + (y as f32) * 50.0;
        store.insert(
            "mem://dem2b.tif",
            make_fn_cog_bytes(8, 8, bounds, 4326, &[&flat, &ramp]),
        );
        // High-precision f64 value that loses precision if quantized through f32
        let exact_val: f64 = 1_000_000.123_456_789;
        store.insert("mem://prec64.tif", make_f64_cog_bytes(4, 4, bounds, exact_val, None));

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let dem_assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(ctx.open_cog("mem://dem2b.tif").await.unwrap())];
        let f64_assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(ctx.open_cog("mem://prec64.tif").await.unwrap())];
        let ortho = OrthoOptions::default();

        // 1. All-COG DEM fast path selecting band 2 via asset_bands
        let dem_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let req_dem = base_req(bounds, &CrsModel::Geographic, 6, 6, &dem_style, &ortho);
        let slope_raw =
            render_mixed_raster_bbox_with_ortho(&ctx, &dem_assets, &req_dem, Some(&[2]))
                .await
                .unwrap();
        let slope_vals = le_bytes_to_f32_vec(&slope_raw, 36);
        assert!(
            slope_vals.iter().any(|&v| v.is_finite() && v > 0.0),
            "sloped band 2 must produce positive slope via all-COG DEM fast path"
        );

        // Hillshade PNG via all-COG DEM fast path
        let hs_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let hs_png = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &dem_assets,
            &BboxRenderRequest { style: &hs_style, format: OutputFormat::Png, ..req_dem },
            Some(&[2]),
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&hs_png).0, 6);

        // 2. Exact f64 multi-COG fast path (RawF64 + NpyF64)
        let sb_style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let req_f64 = BboxRenderRequest {
            format: OutputFormat::RawF64,
            ..base_req(bounds, &CrsModel::Geographic, 4, 4, &sb_style, &ortho)
        };
        let raw_f64 = render_mixed_raster_bbox_with_ortho(&ctx, &f64_assets, &req_f64, None)
            .await
            .unwrap();
        assert_eq!(raw_f64.len(), 16 * 8);
        for chunk in raw_f64.chunks_exact(8) {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            assert!(
                (v - exact_val).abs() < 1e-9,
                "exact f64 fast path must preserve precision: got {v}, expected {exact_val}"
            );
        }

        let npy_f64 = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &f64_assets,
            &BboxRenderRequest { format: OutputFormat::NpyF64, ..req_f64 },
            None,
        )
        .await
        .unwrap();
        assert_eq!(&npy_f64[0..6], b"\x93NUMPY");
    }

    #[tokio::test]
    async fn render_mixed_raster_native_preview_target_grid_and_single_asset() {
        let store = MemoryByteStore::new();
        store.insert("mem://c1.tif", make_const_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], &[10.0]));
        store.insert("mem://c2.tif", make_const_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], &[25.0]));
        store.insert("mem://c3.tif", make_const_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], &[40.0]));
        store.insert("mem://pan.tif", make_const_cog_bytes(8, 8, [1.0, 1.0, 3.0, 3.0], &[60.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let a1 = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://c1.tif").await.unwrap());
        let a2 = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://c2.tif").await.unwrap());
        let a3 = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://c3.tif").await.unwrap());
        let pan = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://pan.tif").await.unwrap());
        let ortho = OrthoOptions::default();

        // Non-pansharpen native_preview=true resolves eff_bbox from asset[0] ([0..4]),
        // ignoring the out-of-bounds req.bbox ([50..60]).
        let sb2 = RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let req = BboxRenderRequest {
            native_preview: true,
            ..base_req([50.0, 50.0, 60.0, 60.0], &CrsModel::Geographic, 4, 4, &sb2, &ortho)
        };
        let raw = render_mixed_raster_bbox_with_ortho(&ctx, &[a1.clone(), a2.clone()], &req, None)
            .await
            .unwrap();
        let vals = le_bytes_to_f32_vec(&raw, 16);
        assert!(vals.iter().all(|&v| (v - 25.0).abs() < 1e-4));

        // Pansharpen native_preview=true resolves eff_bbox from the panchromatic asset (index 3)
        let pan_style = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let raw_pan = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &[a1.clone(), a2, a3, pan],
            &BboxRenderRequest { style: &pan_style, ..req },
            None,
        )
        .await
        .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_pan, 3 * 16).iter().all(|v| v.is_finite()));

        // Single-asset native_preview=true exercises `native_preview && assets.len() == 1`
        let sb1 = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_single = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &[a1],
            &BboxRenderRequest { style: &sb1, ..req },
            None,
        )
        .await
        .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_single, 16).iter().all(|&v| (v - 10.0).abs() < 1e-4));
    }

    #[tokio::test]
    async fn render_mixed_raster_styles_colormaps_nodata_alpha_formula_and_formats() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        let split_fn = |x: u32, _y: u32| if x < 4 { 10.0f32 } else { 99.0f32 };
        store.insert(
            "mem://split.tif",
            make_fn_cog_bytes(8, 8, bounds, 4326, &[&split_fn]),
        );
        store.insert("mem://nir.tif", make_const_cog_bytes(8, 8, bounds, &[30.0]));
        store.insert("mem://blue.tif", make_const_cog_bytes(8, 8, bounds, &[50.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://split.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://nir.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://blue.tif").await.unwrap()),
        ];
        let ortho = OrthoOptions::default();

        // 1. Colormap differentiation (Grayscale vs Viridis) + nodata_override + return_mask
        let sb_gray = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let sb_vir = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Viridis,
        };
        let req_gray = BboxRenderRequest {
            format: OutputFormat::Png,
            nodata_override: Some(99.0),
            return_mask: true,
            ..base_req(bounds, &CrsModel::Geographic, 4, 4, &sb_gray, &ortho)
        };
        let png_gray = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req_gray, None)
            .await
            .unwrap();
        let png_vir = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &sb_vir, ..req_gray },
            None,
        )
        .await
        .unwrap();
        assert_ne!(png_gray, png_vir, "Viridis and Grayscale PNGs must differ");
        // With nodata_override + return_mask=true, PNG has alpha channel (color type 6 = RGBA)
        assert_eq!(png_ihdr_info(&png_vir), (4, 4, 6));

        // With return_mask=false, PNG omits alpha (color type 2 = RGB)
        let png_no_mask = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &sb_vir, return_mask: false, ..req_gray },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&png_no_mask), (4, 4, 2));

        // RawF32 with nodata_override=99.0 -> left half 10.0, right half NaN
        let raw_nd = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { format: OutputFormat::RawF32, ..req_gray },
            None,
        )
        .await
        .unwrap();
        let nd_vals = le_bytes_to_f32_vec(&raw_nd, 16);
        assert!((nd_vals[0] - 10.0).abs() < 1e-4);
        assert!(nd_vals[3].is_nan());

        // 2. RGB with color_formula changes rendered output
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let req_rgb = BboxRenderRequest {
            format: OutputFormat::Png,
            ..base_req(bounds, &CrsModel::Geographic, 4, 4, &rgb, &ortho)
        };
        let png_plain = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req_rgb, None)
            .await
            .unwrap();
        let formula = ColorFormula::parse("Gamma RGB 2.0").unwrap();
        let png_gamma = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { color_formula: Some(&formula), ..req_rgb },
            None,
        )
        .await
        .unwrap();
        assert_ne!(png_plain, png_gamma, "color_formula must alter rendered RGB PNG");

        // 3. Spectral NDVI: (b2 - b1)/(b2 + b1) on left half = (30 - 10)/(30 + 10) = 0.5
        let ndvi = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        };
        let ndvi_raw = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(bounds, &CrsModel::Geographic, 4, 4, &ndvi, &ortho),
            None,
        )
        .await
        .unwrap();
        let ndvi_vals = le_bytes_to_f32_vec(&ndvi_raw, 16);
        assert!((ndvi_vals[0] - 0.5).abs() < 1e-4);

        // 4. SarRgb, LuptonRgb, Terrain, MultiBand
        let sar = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0, -30.0, -5.0],
            rescale_max: [5.0, 0.0, 15.0],
        };
        let sar_png = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &sar, format: OutputFormat::Png, ..req_rgb },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&sar_png).0, 4);

        let lupton = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        let lupton_png = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &lupton, format: OutputFormat::Png, ..req_rgb },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&lupton_png).0, 4);

        let terrain = RenderStyle::Terrain {
            band_1based: 2,
            algorithm: DemAlgorithm::TerrainRgb { nodata_height: Some(0.0) },
            math: None,
        };
        let terrain_png = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &terrain, format: OutputFormat::Png, ..req_rgb },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&terrain_png).0, 4);

        let mb = RenderStyle::MultiBand { bands_1based: vec![3, 2] };
        let mb_raw = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(bounds, &CrsModel::Geographic, 4, 4, &mb, &ortho),
            None,
        )
        .await
        .unwrap();
        let mb_vals = le_bytes_to_f32_vec(&mb_raw, 32);
        assert!(mb_vals[..16].iter().all(|&v| (v - 50.0).abs() < 1e-4));
        assert!(mb_vals[16..].iter().all(|&v| (v - 30.0).abs() < 1e-4));
    }

    #[tokio::test]
    async fn render_mixed_raster_unscale_and_direct_lookup_custom_lut() {
        let bounds = [0.0, 0.0, 4.0, 4.0];
        let xml = r#"<GDALMetadata><Item name="SCALE" sample="0">2.0</Item><Item name="OFFSET" sample="0">10.0</Item></GDALMetadata>"#;
        let store = MemoryByteStore::new();
        store.insert("mem://scaled.tif", make_f64_cog_bytes(4, 4, bounds, 5.0, Some(xml)));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> =
            vec![StacRasterAsset::Cog(ctx.open_cog("mem://scaled.tif").await.unwrap())];
        let ortho = OrthoOptions::default();
        let sb = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let req = base_req(bounds, &CrsModel::Geographic, 4, 4, &sb, &ortho);

        // unscale=false -> raw value 5.0
        let raw_no = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req, None).await.unwrap();
        assert!(le_bytes_to_f32_vec(&raw_no, 16).iter().all(|&v| (v - 5.0).abs() < 1e-4));

        // unscale=true -> 5.0 * 2.0 + 10.0 = 20.0
        let raw_yes = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { unscale: true, ..req },
            None,
        )
        .await
        .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_yes, 16).iter().all(|&v| (v - 20.0).abs() < 1e-4));

        // Direct-lookup CustomColormap with unscale=true vs unscale=false produces distinct PNGs
        // (raw 5 -> red [255,0,0,255], unscaled 20 -> green [0,255,0,255])
        let lut = CustomColormap::from_json_str(
            r#"{"5": [255, 0, 0, 255], "20": [0, 255, 0, 255]}"#,
            false,
        )
        .unwrap();
        assert!(lut.uses_direct_lookup());
        let png_raw_lut = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest {
                format: OutputFormat::Png,
                custom_lut: Some(&lut),
                unscale: false,
                ..req
            },
            None,
        )
        .await
        .unwrap();
        let png_unscaled_lut = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest {
                format: OutputFormat::Png,
                custom_lut: Some(&lut),
                unscale: true,
                ..req
            },
            None,
        )
        .await
        .unwrap();
        assert_ne!(png_raw_lut, png_unscaled_lut);
    }

    #[tokio::test]
    async fn render_mixed_raster_pansharpen_cog_path() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://ms_r.tif", make_const_cog_bytes(4, 4, bounds, &[20.0]));
        store.insert("mem://ms_g.tif", make_const_cog_bytes(4, 4, bounds, &[40.0]));
        store.insert("mem://ms_b.tif", make_const_cog_bytes(4, 4, bounds, &[60.0]));
        store.insert("mem://pan.tif", make_const_cog_bytes(8, 8, bounds, &[80.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://ms_r.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://ms_g.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://ms_b.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://pan.tif").await.unwrap()),
        ];
        let ortho = OrthoOptions::default();
        let pan_style = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let req = base_req(bounds, &CrsModel::Geographic, 8, 8, &pan_style, &ortho);
        let png = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { format: OutputFormat::Png, ..req },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&png).0, 8);

        let raw = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req, None).await.unwrap();
        let vals = le_bytes_to_f32_vec(&raw, 3 * 64);
        assert!(vals.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[tokio::test]
    async fn render_mixed_raster_speckle_halo_post_to_db_and_poly_mask() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://vv.tif", make_const_cog_bytes(8, 8, bounds, &[100.0]));
        store.insert("mem://vh.tif", make_const_cog_bytes(8, 8, bounds, &[10.0]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://vv.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://vh.tif").await.unwrap()),
        ];
        let ortho = OrthoOptions::default();

        // 1. Speckle Lee (to_db=false, post=None) on constant 100.0 -> ~100.0
        let sp_lin = RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: false },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [200.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let req = base_req([1.0, 1.0, 7.0, 7.0], &CrsModel::Geographic, 4, 4, &sp_lin, &ortho);
        let raw_lin = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req, None)
            .await
            .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_lin, 16).iter().all(|&v| (v - 100.0).abs() < 1e-3));

        // 2. Speckle Lee (to_db=true, post=None) on constant 100.0 -> 10*log10(100) = 20.0 dB
        let sp_db = RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: true },
            post: None,
            rescale_min: [-30.0; 3],
            rescale_max: [30.0; 3],
            colormap: ColormapName::Grayscale,
        };
        let raw_db = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &sp_db, ..req },
            None,
        )
        .await
        .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_db, 16).iter().all(|&v| (v - 20.0).abs() < 1e-2));

        // 3. Speckle with post=Some(SarRgb) AND algorithm.to_db()==true strips to_db before filter
        let sp_post = RenderStyle::Speckle {
            bands_1based: vec![1, 2],
            algorithm: SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: true },
            post: Some(SpectralExpr::SarRgb),
            rescale_min: [-25.0, -30.0, -5.0],
            rescale_max: [25.0, 20.0, 20.0],
            colormap: ColormapName::Grayscale,
        };
        let png_post = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { style: &sp_post, format: OutputFormat::Png, ..req },
            None,
        )
        .await
        .unwrap();
        assert_eq!(png_ihdr_info(&png_post).0, 4);

        // 4. Speckle with poly_mask masks outside pixels to NaN via halo_poly_keep
        let pm = rect_poly_mask(1.0, 1.0, 4.0, 7.0);
        let raw_pm = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { poly_mask: Some(&pm), ..req },
            None,
        )
        .await
        .unwrap();
        let pm_vals = le_bytes_to_f32_vec(&raw_pm, 16);
        assert!(pm_vals[0].is_finite(), "inside polygon must stay finite");
        assert!(pm_vals[3].is_nan(), "outside polygon must be masked to NaN");
    }

    #[tokio::test]
    async fn render_mixed_raster_complex_and_complex_coherence_with_poly_mask() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        let (cos45, sin45) = (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2);
        let (re1, im1) = (3.0f32, 4.0f32);
        let (re2, im2) = (re1 * cos45 - im1 * sin45, re1 * sin45 + im1 * cos45);
        store.insert("mem://slc1.tif", make_cfloat32_cog_bytes(8, 8, bounds, &[(re1, im1)]));
        store.insert("mem://slc2.tif", make_cfloat32_cog_bytes(8, 8, bounds, &[(re2, im2)]));
        store.insert(
            "mem://slc_2b.tif",
            make_cfloat32_cog_bytes(8, 8, bounds, &[(re1, im1), (re2, im2)]),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let s1 = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://slc1.tif").await.unwrap());
        let s2 = StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://slc2.tif").await.unwrap());
        let s2b =
            StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://slc_2b.tif").await.unwrap());
        let assets = vec![s1, s2];
        let ortho = OrthoOptions::default();

        // 1. RenderStyle::Complex across Real, Imag, Amplitude, Intensity
        for (mode, expected) in [
            (ComplexMode::Real, 3.0f32),
            (ComplexMode::Imag, 4.0),
            (ComplexMode::Amplitude, 5.0),
            (ComplexMode::Intensity, 25.0),
        ] {
            let style = RenderStyle::Complex {
                band_1based: 1,
                mode,
                rescale: (0.0, 30.0),
                colormap: ColormapName::Grayscale,
            };
            let req = base_req(bounds, &CrsModel::Geographic, 4, 4, &style, &ortho);
            let raw = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req, None)
                .await
                .unwrap();
            let vals = le_bytes_to_f32_vec(&raw, 16);
            assert!(
                vals.iter().all(|&v| (v - expected).abs() < 1e-3),
                "Complex {mode:?} expected {expected}, got {:?}",
                &vals[..4]
            );
        }

        // 2. RenderStyle::ComplexCoherence on correlated pair -> ~1.0
        let coh_style = RenderStyle::ComplexCoherence {
            bands_1based: [1, 2],
            window: 3,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Viridis,
        };
        let req_coh =
            base_req([1.0, 1.0, 7.0, 7.0], &CrsModel::Geographic, 4, 4, &coh_style, &ortho);
        let raw_coh = render_mixed_raster_bbox_with_ortho(&ctx, &assets, &req_coh, None)
            .await
            .unwrap();
        let coh_vals = le_bytes_to_f32_vec(&raw_coh, 16);
        assert!(
            coh_vals.iter().all(|&v| v > 0.99 && v <= 1.001),
            "coherent SLC pair must yield coherence ~1.0, got {:?}",
            &coh_vals[..4]
        );

        // 3. ComplexCoherence with poly_mask masks outside pixels to NaN
        let pm = rect_poly_mask(1.0, 1.0, 4.0, 7.0);
        let raw_coh_pm = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest { poly_mask: Some(&pm), ..req_coh },
            None,
        )
        .await
        .unwrap();
        let coh_pm = le_bytes_to_f32_vec(&raw_coh_pm, 16);
        assert!(coh_pm[0] > 0.99);
        assert!(coh_pm[3].is_nan());

        // 4. ComplexCoherence with asset_bands selecting bands 1 and 2 from a 2-band SLC COG
        let raw_coh_ab = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &[s2b.clone(), s2b],
            &req_coh,
            Some(&[1, 2]),
        )
        .await
        .unwrap();
        assert!(le_bytes_to_f32_vec(&raw_coh_ab, 16).iter().all(|&v| v > 0.99));
    }

    #[tokio::test]
    async fn render_mixed_raster_expr_vm_rgb_multi_footprint_masks_and_focal_halo() {
        let store = MemoryByteStore::new();
        // Left covers [0..4, 0..4] (val=10), Right covers [2..6, 0..4] (val=30)
        // Over [0..6, 0..4] at 6x2: cols 0..2 left-only, 2..4 overlap, 4..6 right-only
        store.insert("mem://left.tif", make_const_cog_bytes(16, 16, [0.0, 0.0, 4.0, 4.0], &[10.0]));
        store.insert(
            "mem://right.tif",
            make_const_cog_bytes(16, 16, [2.0, 0.0, 6.0, 4.0], &[30.0]),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let assets: Vec<StacRasterAsset<MemoryByteStore>> = vec![
            StacRasterAsset::Cog(ctx.open_cog("mem://left.tif").await.unwrap()),
            StacRasterAsset::Cog(ctx.open_cog("mem://right.tif").await.unwrap()),
        ];
        let bbox = [0.0, 0.0, 6.0, 4.0];
        let ortho = OrthoOptions::default();

        // 1. ExprVm constant expression uses slot 0 footprint mask (cols 0..4 = 42, cols 4..6 = NaN)
        let vm_const = RenderStyle::ExprVm {
            prog: ExprProgram::compile("42").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_const = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(bbox, &CrsModel::Geographic, 6, 2, &vm_const, &ortho),
            None,
        )
        .await
        .unwrap();
        let v_const = le_bytes_to_f32_vec(&raw_const, 12);
        assert!((v_const[0] - 42.0).abs() < 1e-4);
        assert!((v_const[3] - 42.0).abs() < 1e-4);
        assert!(v_const[4].is_nan());
        assert!(v_const[5].is_nan());

        // 2. ExprVm with where(...) uses union footprint mask (cols 0..4 = 10, cols 4..6 = 30)
        let vm_where = RenderStyle::ExprVm {
            prog: ExprProgram::compile("where(isnan(b1), b2, b1)").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_where = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(bbox, &CrsModel::Geographic, 6, 2, &vm_where, &ortho),
            None,
        )
        .await
        .unwrap();
        let v_where = le_bytes_to_f32_vec(&raw_where, 12);
        assert!((v_where[0] - 10.0).abs() < 1e-4);
        assert!((v_where[3] - 10.0).abs() < 1e-4);
        assert!((v_where[4] - 30.0).abs() < 1e-4);
        assert!((v_where[5] - 30.0).abs() < 1e-4);

        // 3. ExprRgb with mixed mask requirements: normal, constant, where(...)
        let expr_rgb = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b1 + b2").unwrap(),
                ExprProgram::compile("7").unwrap(),
                ExprProgram::compile("where(isnan(b1), b2, b1)").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let raw_rgb = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(bbox, &CrsModel::Geographic, 6, 2, &expr_rgb, &ortho),
            None,
        )
        .await
        .unwrap();
        let v_rgb = le_bytes_to_f32_vec(&raw_rgb, 36);
        // Ch 0 (b1+b2): overlap col 2 = 40.0, left-only col 0 = NaN
        assert!(v_rgb[0].is_nan());
        assert!((v_rgb[2] - 40.0).abs() < 1e-4);
        // Ch 1 (const 7): slot 0 footprint -> col 0 = 7.0, col 5 = NaN
        assert!((v_rgb[12] - 7.0).abs() < 1e-4);
        assert!(v_rgb[12 + 5].is_nan());
        // Ch 2 (where): union footprint -> col 0 = 10.0, col 5 = 30.0
        assert!((v_rgb[24] - 10.0).abs() < 1e-4);
        assert!((v_rgb[24 + 5] - 30.0).abs() < 1e-4);

        // 4. ExprVm / ExprRgb / ExprMulti with focal halo + poly_mask
        let inner_bbox = [0.5, 0.5, 3.5, 3.5];
        let pm = rect_poly_mask(0.5, 0.5, 2.0, 3.5);
        let vm_halo = RenderStyle::ExprVm {
            prog: ExprProgram::compile("focal_mean(b1, 3)").unwrap(),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let raw_vm_halo = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &BboxRenderRequest {
                poly_mask: Some(&pm),
                ..base_req(inner_bbox, &CrsModel::Geographic, 4, 4, &vm_halo, &ortho)
            },
            None,
        )
        .await
        .unwrap();
        let v_halo = le_bytes_to_f32_vec(&raw_vm_halo, 16);
        assert!((v_halo[0] - 10.0).abs() < 1e-4);
        assert!(v_halo[3].is_nan(), "poly_mask must mask focal halo output outside polygon");

        let rgb_halo = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("focal_mean(b1, 3)").unwrap(),
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b1 * 2").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let raw_rgb_halo = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(inner_bbox, &CrsModel::Geographic, 4, 4, &rgb_halo, &ortho),
            None,
        )
        .await
        .unwrap();
        let v_rgb_halo = le_bytes_to_f32_vec(&raw_rgb_halo, 48);
        assert!((v_rgb_halo[0] - 10.0).abs() < 1e-4);
        assert!((v_rgb_halo[32] - 20.0).abs() < 1e-4);

        let multi_halo = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("focal_mean(b1, 3)").unwrap(),
                ExprProgram::compile("99").unwrap(),
            ],
        };
        let raw_multi_halo = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &assets,
            &base_req(inner_bbox, &CrsModel::Geographic, 4, 4, &multi_halo, &ortho),
            None,
        )
        .await
        .unwrap();
        let v_mh = le_bytes_to_f32_vec(&raw_multi_halo, 32);
        assert!((v_mh[0] - 10.0).abs() < 1e-4);
        assert!((v_mh[16] - 99.0).abs() < 1e-4);
    }

    #[cfg(feature = "zarr")]
    #[tokio::test]
    async fn render_mixed_raster_zarr_dem_halo_native_preview_and_pansharpen_error() {
        let bounds = [0.0, 0.0, 8.0, 8.0];
        let store = MemoryByteStore::new();
        store.insert("mem://cog.tif", make_const_cog_bytes(8, 8, bounds, &[10.0]));
        // Sloped 4x4 elevation grid for Zarr DEM halo evaluation
        let mut sloped = [0.0f32; 16];
        for y in 0..4 {
            for x in 0..4 {
                sloped[y * 4 + x] = (x as f32) * 200.0 + (y as f32) * 100.0;
            }
        }
        insert_zarr_v2_4x4(&store, "mem://dem.zarr", bounds, &sloped);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);

        let cog_asset =
            StacRasterAsset::<MemoryByteStore>::Cog(ctx.open_cog("mem://cog.tif").await.unwrap());
        let zarr_opened = crate::zarr::open_zarr_asset(
            &ctx.store,
            &ctx.zarr_caches,
            "mem://dem.zarr",
            &crate::zarr::ZarrAssetOpenOpts {
                variable_hint: Some("elev"),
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

        // 1. Zarr DEM bypasses try_render_all_cog_dem and runs dem_halo + evaluate_and_encode_mixed_planes
        let dem_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let req_dem = base_req(bounds, &CrsModel::Geographic, 4, 4, &dem_style, &ortho);
        let raw_slope = render_mixed_raster_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&zarr_asset),
            &req_dem,
            None,
        )
        .await
        .unwrap();
        let slopes = le_bytes_to_f32_vec(&raw_slope, 16);
        assert!(
            slopes.iter().any(|&v| v.is_finite() && v > 0.0),
            "Zarr DEM slope via dem_halo must produce positive values"
        );

        // With poly_mask on Zarr DEM -> exercises halo_poly_keep with dem_halo
        let pm = rect_poly_mask(0.0, 0.0, 4.0, 8.0);
        let raw_slope_pm = render_mixed_raster_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&zarr_asset),
            &BboxRenderRequest { poly_mask: Some(&pm), ..req_dem },
            None,
        )
        .await
        .unwrap();
        let slopes_pm = le_bytes_to_f32_vec(&raw_slope_pm, 16);
        assert!(slopes_pm[3].is_nan(), "outside polygon must be NaN on Zarr DEM");

        // 2. Zarr native_preview=true uses Zarr's native bounds/CRS
        let sb = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1000.0),
            colormap: ColormapName::Grayscale,
        };
        let z_native = render_mixed_raster_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&zarr_asset),
            &BboxRenderRequest {
                native_preview: true,
                ..base_req([50.0, 50.0, 60.0, 60.0], &CrsModel::Geographic, 4, 4, &sb, &ortho)
            },
            None,
        )
        .await
        .unwrap();
        let z_vals = le_bytes_to_f32_vec(&z_native, 16);
        assert!(z_vals.iter().all(|v| v.is_finite()));

        // 3. Pansharpen on mixed COG+Zarr rejects with BadRequest
        let pan = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 1, 2, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [100.0; 3],
        };
        let err = render_mixed_raster_bbox_with_ortho(
            &ctx,
            &[cog_asset, zarr_asset],
            &base_req(bounds, &CrsModel::Geographic, 4, 4, &pan, &ortho),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("pansharpen algorithm requires COG assets")),
            "expected pansharpen COG-only BadRequest, got {err:?}"
        );
    }
}
