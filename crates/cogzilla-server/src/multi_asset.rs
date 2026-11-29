use std::sync::Arc;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode,
};

use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stac::StacRasterAsset;
use crate::stats::{
    PolygonMask, encode_rgba_output, render_bbox_impl_with_ortho,
    resolve_cog_grid_for_bbox,
};

/// Sample one slot (`Cog` or `Zarr`) into a `(w * h)` `f32` plane in `(eff_bbox, eff_crs)`.
#[allow(clippy::too_many_arguments)]
async fn sample_slot_plane(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
    native_preview: bool,
) -> Result<Vec<f32>, EngineError> {
    sample_slot_plane_mode(
        engine,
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
async fn sample_slot_plane_mode(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    src_band: u16,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    return_mask: bool,
    sub_unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
    native_preview: bool,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> Result<Vec<f32>, EngineError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [cog.clone()];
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
                engine,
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
            crate::http::zarr::sample_zarr_plane(
                zarr,
                eff_bbox,
                eff_crs,
                w as u32,
                h as u32,
                poly_mask,
                resample,
                nodata_override,
                sub_unscale,
                native_preview,
            )
            .await
        }
    }
}

/// Sample footprint mask (`true` where pixel lands inside `asset` and optional `poly_mask`).
#[allow(clippy::too_many_arguments)]
async fn sample_slot_footprint(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    mask_band: &BandRequest,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Vec<bool>, EngineError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let single_cog = [cog.clone()];
            let raw = Box::pin(render_bbox_impl_with_ortho(
                engine,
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
        StacRasterAsset::Zarr(zarr) => Ok(crate::http::zarr::sample_zarr_footprint(
            zarr,
            eff_bbox,
            eff_crs,
            w as u32,
            h as u32,
            poly_mask,
        )),
    }
}

/// Combined slot footprint OR-mask across all bands referenced by `prog`.
#[allow(clippy::too_many_arguments)]
async fn resolve_expr_footprint_mask(
    engine: &TileEngine,
    assets: &[StacRasterAsset],
    prog: &cogzilla_kernel::ExprProgram,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    mask_band: &BandRequest,
    ortho: &crate::ortho::OrthoOptions,
    cache: &mut Vec<(usize, Vec<bool>)>,
) -> Result<Vec<bool>, EngineError> {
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
    let mut combined = vec![false; w * h];
    for slot in slots {
        if let Some((_, cached)) = cache.iter().find(|(k, _)| *k == slot) {
            for (dst, &v) in combined.iter_mut().zip(cached.iter()) {
                *dst |= v;
            }
            continue;
        }
        let mask_vec = sample_slot_footprint(
            engine,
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
        for (dst, &v) in combined.iter_mut().zip(mask_vec.iter()) {
            *dst |= v;
        }
        cache.push((slot, mask_vec));
    }
    Ok(combined)
}

/// Fallback multi-COG / STAC renderer when assets have mixed resolutions, tile grids, overview
/// counts, or CRSes (e.g. Sentinel-2 10m + 20m bands). Samples each needed asset independently
/// into a `(w * h)` f32 plane in the target CRS, then evaluates the band math / styling / encoding.
/// Render a multi-asset request where each slot in `cogs` selects a specific 1-based band
/// from `asset_bands` (for multi-asset STAC `?asset_bidx=a|2&asset_bidx=b|1`).
#[allow(clippy::too_many_arguments)]
pub async fn render_multi_asset_bbox(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
) -> Result<Bytes, EngineError> {
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    render_mixed_grid_bbox_with_ortho(
        engine,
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
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn render_multi_asset_bbox_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    asset_bands: &[u16],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    let w = (width as usize).clamp(1, 4096);
    let h = (height as usize).clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    render_mixed_grid_bbox_with_ortho(
        engine,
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
pub(crate) async fn render_mixed_grid_bbox_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    let assets: Vec<StacRasterAsset> = cogs.iter().cloned().map(StacRasterAsset::Cog).collect();
    render_mixed_raster_bbox_with_ortho(
        engine,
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
/// compositing / band math / DEM evaluation (#715), honouring active RPC orthorectification options.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn render_mixed_raster_bbox_with_ortho(
    engine: &TileEngine,
    assets: &[StacRasterAsset],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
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
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    let w = w.clamp(1, 4096);
    let h = h.clamp(1, 4096);
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    let max_b = assets.len() as u16;
    let all_cogs = assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
    if all_cogs
        && let BandRequest::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } = bands
    {
        let cogs: Vec<Arc<OpenedCog>> = assets
            .iter()
            .filter_map(|a| a.as_cog().cloned())
            .collect();
        let slot_band = |slot: u16| asset_bands.and_then(|ab| ab.get((slot - 1) as usize).copied()).unwrap_or(1);
        let wanted: Vec<u16> = math.as_ref().map_or_else(|| vec![*band_1based], |prog| prog.used_bands.clone());
        for &b in &wanted {
            if b == 0 || b > max_b {
                return Err(EngineError::BadRequest(format!("band {b} out of range (dataset has {max_b} assets)")));
            }
        }
        let (read_cogs, single_dem) = match math {
            None => (
                vec![cogs[(*band_1based - 1) as usize].clone()],
                BandRequest::Dem {
                    band_1based: slot_band(*band_1based),
                    algorithm: *algorithm,
                    rescale: *rescale,
                    colormap: *colormap,
                    math: None,
                },
            ),
            Some(prog) => {
                let first = &cogs[(wanted[0] - 1) as usize];
                let mut remapped = prog.clone();
                let read_cogs = if wanted.iter().all(|&b| Arc::ptr_eq(&cogs[(b - 1) as usize], first)) {
                    remapped.used_bands = wanted.iter().map(|&b| slot_band(b)).collect();
                    vec![first.clone()]
                } else if wanted.iter().all(|&b| slot_band(b) == 1) {
                    let mut read: Vec<Arc<cogzilla_io::OpenedCog>> = Vec::new();
                    remapped.used_bands = wanted
                        .iter()
                        .map(|&b| {
                            let cog = &cogs[(b - 1) as usize];
                            let at = read.iter().position(|c| Arc::ptr_eq(c, cog)).unwrap_or_else(|| {
                                read.push(cog.clone());
                                read.len() - 1
                            });
                            (at + 1) as u16
                        })
                        .collect();
                    if !crate::engine::cogs_share_base_grid(&read) {
                        return Err(EngineError::BadRequest(
                            "a terrain algorithm over band math reads assets on one grid".into(),
                        ));
                    }
                    read
                } else {
                    return Err(EngineError::BadRequest(
                        "a terrain algorithm over band math reads the bands of one asset, or the first band of several".into(),
                    ));
                };
                (
                    read_cogs,
                    BandRequest::Dem {
                        band_1based: 1,
                        algorithm: *algorithm,
                        rescale: *rescale,
                        colormap: *colormap,
                        math: Some(remapped),
                    },
                )
            }
        };
        let single_cog = read_cogs;
        return Box::pin(render_bbox_impl_with_ortho(
            engine,
            &single_cog,
            bbox,
            dst_crs,
            native_preview,
            w as u32,
            h as u32,
            poly_mask,
            &single_dem,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho,
        ))
        .await;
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
    let (eff_bbox, eff_crs) = if native_preview {
        match &assets[grid_idx] {
            StacRasterAsset::Cog(cog0) => {
                native_crs_owned = cogzilla_proj::CrsModel::from_geo_keys(&cog0.index.geo_keys)?;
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
                native_crs_owned = z0.geo.crs.model.clone();
                (z0.geo.bounds, &native_crs_owned)
            }
        }
    } else {
        (bbox, dst_crs)
    };
    let mut needed: Vec<u16> = Vec::new();
    let mut push_b = |b: u16| -> Result<(), EngineError> {
        if b == 0 || b > max_b {
            return Err(EngineError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
        if !needed.contains(&b) {
            needed.push(b);
        }
        Ok(())
    };
    match bands {
        BandRequest::Terrain { math: Some(prog), .. }
        | BandRequest::Dem { math: Some(prog), .. } => {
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
        BandRequest::Spectral { expr, bands_1based, .. } => {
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
        BandRequest::MultiBand { bands_1based }
        | BandRequest::Speckle { bands_1based, .. } => {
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
            return Err(EngineError::BadRequest(
                "pansharpen algorithm requires COG assets".into(),
            ));
        }
        let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
            assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_pansharpen_strips(
            engine,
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
        && (crate::engine::needs_source_unscale(bands, format)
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
            Some((
                algorithm.resolve_for_pixel_size(step_x),
                algorithm.resolve_for_pixel_size(step_x).halo_pixels().max(1) as usize,
            ))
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
    if let BandRequest::ComplexCoherence { bands_1based, window, .. } = bands {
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
                engine, asset, src_band, pad_bbox, eff_crs, pw, ph, None, resample,
                nodata_override, return_mask, sub_unscale, ortho, false,
                Some(cogzilla_raster::ComplexMode::Real),
            ).await?;
            let im = sample_slot_plane_mode(
                engine, asset, src_band, pad_bbox, eff_crs, pw, ph, None, resample,
                nodata_override, return_mask, sub_unscale, ortho, false,
                Some(cogzilla_raster::ComplexMode::Imag),
            ).await?;
            comp_pairs.push((re, im));
        }
        let mut coh = cogzilla_kernel::eval_coherence_plane(
            &comp_pairs[0].0, &comp_pairs[0].1, &comp_pairs[1].0, &comp_pairs[1].1, w, h, halo,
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
                    engine,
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
                    let mut filtered = cogzilla_kernel::speckle_filter_plane(&padded, w, h, filter_alg);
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
                    engine,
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
                    engine,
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

    let prog_needs_mask = |p: &cogzilla_kernel::ExprProgram| {
        p.used_bands.is_empty() || p.contains_where()
    };
    let mut single_cog_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    let one_prog = cogzilla_kernel::ExprProgram::compile("1").map_err(EngineError::BadRequest)?;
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
                    engine,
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
                        engine,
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
                        engine,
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

    // DEM algorithms evaluated directly over sampled plane(s) when Zarr assets participate.
    let (dem_derived, dem_shaded_rgba): (Option<Vec<f32>>, Option<Vec<u8>>) = match bands {
        BandRequest::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => {
            let (resolved, halo) = dem_halo.unwrap_or((*algorithm, algorithm.halo_pixels().max(1) as usize));
            let rw = w + 2 * halo;
            let rh = h + 2 * halo;
            let base: Vec<f32> = match math {
                Some(prog) => {
                    let inputs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                    let mut vals = vec![0.0f32; inputs.len()];
                    (0..rw * rh)
                        .map(|i| {
                            for (v, p) in vals.iter_mut().zip(&inputs) {
                                *v = p[i];
                            }
                            if vals.iter().any(|v| v.is_nan()) {
                                f32::NAN
                            } else {
                                cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                            }
                        })
                        .collect()
                }
                None => get_plane(*band_1based).to_vec(),
            };
            let mut dx = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64))
                .abs()
                .max(1e-12);
            let mut dy = ((eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64))
                .abs()
                .max(1e-12);
            if resolved.uses_ground_meters() {
                if eff_crs.is_geographic() {
                    let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                        .meters_per_degree(0.5 * (eff_bbox[1] + eff_bbox[3]));
                    dx = (dx * mx).max(1e-6);
                    dy = (dy * my).max(1e-6);
                } else if matches!(eff_crs, cogzilla_proj::CrsModel::Epsg3857) {
                    let c = cogzilla_proj::mercator_cos_lat(0.5 * (eff_bbox[1] + eff_bbox[3]));
                    dx = (dx * c).max(1e-6);
                    dy = (dy * c).max(1e-6);
                }
            }
            if resolved.is_colorized_rgba() {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                let lut_rgb = &colormap.lut().rgb;
                let mut rgba_out = vec![0u8; w * h * 4];
                if resolved.uses_horizon_lighting() {
                    let all_fin = base.iter().all(|v| v.is_finite());
                    let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                        &base,
                        w,
                        h,
                        halo,
                        dx as f32,
                        dy as f32,
                        rescale.0,
                        inv,
                        lut_rgb,
                        custom_lut,
                        resolved,
                        all_fin,
                    );
                    for (idx, px) in h_rgba.into_iter().enumerate() {
                        if dem_poly_keep.as_ref().is_some_and(|k| !k[idx]) {
                            continue;
                        }
                        rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                    }
                } else {
                    for row in 0..h {
                        let r0 = (row + halo - 1) * rw;
                        let r1 = (row + halo) * rw;
                        let r2 = (row + halo + 1) * rw;
                        for col in 0..w {
                            let idx = row * w + col;
                            if dem_poly_keep.as_ref().is_some_and(|k| !k[idx]) {
                                continue;
                            }
                            let cx = col + halo;
                            let px = cogzilla_kernel::eval_shaded_relief_pixel(
                                base[r0 + cx],
                                base[r1 + cx - 1],
                                base[r1 + cx],
                                base[r1 + cx + 1],
                                base[r2 + cx],
                                rescale.0,
                                inv,
                                lut_rgb,
                                custom_lut,
                                resolved,
                            );
                            rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                        }
                    }
                }
                (None, Some(rgba_out))
            } else if resolved.is_horizon() {
                let mut out = cogzilla_kernel::eval_horizon_plane(
                    &base,
                    w,
                    h,
                    halo,
                    dx as f32,
                    dy as f32,
                    resolved,
                );
                if let Some(ref keep) = dem_poly_keep {
                    for (px, &ok) in out.iter_mut().zip(keep.iter()) {
                        if !ok {
                            *px = f32::NAN;
                        }
                    }
                }
                (Some(out), None)
            } else if let cogzilla_raster::DemAlgorithm::Tpi {
                radius, normalize, ..
            } = resolved
                && radius > 1
            {
                let mut out = cogzilla_kernel::eval_tpi_windowed(&base, w, h, halo);
                if normalize {
                    let inv_r = (1.0 / ((radius as f64) * (0.5 * (dx + dy)).max(1e-9))) as f32;
                    for v in &mut out {
                        *v *= inv_r;
                    }
                }
                if let Some(ref keep) = dem_poly_keep {
                    for (px, &ok) in out.iter_mut().zip(keep.iter()) {
                        if !ok {
                            *px = f32::NAN;
                        }
                    }
                }
                (Some(out), None)
            } else {
                let inv_dx = (1.0 / dx) as f32;
                let inv_dy = (1.0 / dy) as f32;
                let mut out = vec![f32::NAN; w * h];
                for row in 0..h {
                    let r0 = (row + halo - 1) * rw;
                    let r1 = (row + halo) * rw;
                    let r2 = (row + halo + 1) * rw;
                    for col in 0..w {
                        let idx = row * w + col;
                        if dem_poly_keep.as_ref().is_some_and(|k| !k[idx]) {
                            continue;
                        }
                        let stencil = cogzilla_kernel::DemStencil3x3::from_ring(
                            &base,
                            r0,
                            r1,
                            r2,
                            col + halo,
                        );
                        out[idx] = cogzilla_kernel::eval_dem_stencil(
                            stencil, inv_dx, inv_dy, resolved,
                        );
                    }
                }
                (Some(out), None)
            }
        }
        _ => (None, None),
    };
    // A terrain encoding over band math: the band math over the resampled bands, pixel by
    // pixel (missing where any band is), as rio-tiler reads an expression before an algorithm.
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
                            return f32::NAN;
                        }
                        cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                    })
                    .collect(),
            )
        }
        _ => None,
    };
    let terrain_plane = |b1: u16| -> &[f32] { terrain_math.as_deref().unwrap_or_else(|| get_plane(b1)) };
    let speckle_outputs: Option<Vec<Vec<f32>>> = match bands {
        BandRequest::Speckle {
            bands_1based,
            post,
            ..
        } => {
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

    let eval_expr_halo_plane =
        |prog: &cogzilla_kernel::ExprProgram, valid_mask: Option<&[bool]>| -> Vec<f32> {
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

    let npix = w * h;
    if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
        let mut out = BytesMut::with_capacity(npix * 4);
        let nb: usize = match bands {
            BandRequest::Single { band_1based, .. } => {
                for &v in get_plane(*band_1based) {
                    out.put_slice(&v.to_le_bytes());
                }
                1
            }
            BandRequest::Dem { band_1based, .. } => {
                if let Some(ref srgba) = dem_shaded_rgba {
                    let mut g_p = Vec::with_capacity(npix * 4);
                    let mut b_p = Vec::with_capacity(npix * 4);
                    for i in 0..npix {
                        if srgba[i * 4 + 3] == 0 {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                            b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                        } else {
                            out.put_slice(&f32::from(srgba[i * 4]).to_le_bytes());
                            g_p.extend_from_slice(&f32::from(srgba[i * 4 + 1]).to_le_bytes());
                            b_p.extend_from_slice(&f32::from(srgba[i * 4 + 2]).to_le_bytes());
                        }
                    }
                    out.put_slice(&g_p);
                    out.put_slice(&b_p);
                    3
                } else {
                    let p = dem_derived.as_deref().unwrap_or_else(|| get_plane(*band_1based));
                    for &v in p {
                        out.put_slice(&v.to_le_bytes());
                    }
                    1
                }
            }
            BandRequest::Terrain {
                band_1based,
                algorithm,
                ..
            } => {
                let p = terrain_plane(*band_1based);
                let mut g_p = Vec::with_capacity(npix * 4);
                let mut b_p = Vec::with_capacity(npix * 4);
                for &elev in p {
                    if elev.is_nan() {
                        out.put_slice(&f32::NAN.to_le_bytes());
                        g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                        b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                    } else {
                        let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, elev);
                        out.put_slice(&(r as f32).to_le_bytes());
                        g_p.extend_from_slice(&(g as f32).to_le_bytes());
                        b_p.extend_from_slice(&(b as f32).to_le_bytes());
                    }
                }
                out.put_slice(&g_p);
                out.put_slice(&b_p);
                3
            }
            BandRequest::Rgb { bands_1based, .. } => {
                for &b in bands_1based {
                    for &v in get_plane(b) {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
                3
            }
            BandRequest::Spectral {
                bands_1based, expr, ..
            } => {
                let nb = expr.required_bands();
                let planes: Vec<&[f32]> = bands_1based[..nb].iter().map(|&b| get_plane(b)).collect();
                let mut vals = [0.0f32; 4];
                for i in 0..npix {
                    let mut nan = false;
                    for j in 0..nb {
                        let v = planes[j][i];
                        if v.is_nan() {
                            nan = true;
                            break;
                        }
                        vals[j] = v;
                    }
                    let out_v = if nan { f32::NAN } else { expr.eval_slice(&vals[..nb]) };
                    out.put_slice(&out_v.to_le_bytes());
                }
                1
            }
            BandRequest::LuptonRgb {
                bands_1based,
                params,
            } => {
                let p0 = get_plane(bands_1based[0]);
                let p1 = get_plane(bands_1based[1]);
                let p2 = get_plane(bands_1based[2]);
                if let Some(gpu) = engine.gpu.as_deref()
                    && let Some(raw) = gpu.try_eval_lupton_rgb_planes(
                        [p0, p1, p2],
                        w,
                        h,
                        params,
                        OutputFormat::RawF32,
                        None,
                        return_mask,
                    )
                {
                    engine
                        .stats
                        .gpu_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if format == OutputFormat::Npy {
                        return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                            raw,
                            3,
                            h as u32,
                            w as u32,
                            return_mask,
                        ));
                    }
                    return Ok(raw);
                }
                let mut g_p = Vec::with_capacity(npix * 4);
                let mut b_p = Vec::with_capacity(npix * 4);
                for i in 0..npix {
                    let (r, g, b) = (p0[i], p1[i], p2[i]);
                    if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                        out.put_slice(&f32::NAN.to_le_bytes());
                        g_p.extend_from_slice(&f32::NAN.to_le_bytes());
                        b_p.extend_from_slice(&f32::NAN.to_le_bytes());
                    } else {
                        let [rf, gf, bf] = cogzilla_kernel::lupton_rgb_f32(
                            if r.is_finite() { r } else { 0.0 },
                            if g.is_finite() { g } else { 0.0 },
                            if b.is_finite() { b } else { 0.0 },
                            params,
                        );
                        out.put_slice(&rf.to_le_bytes());
                        g_p.extend_from_slice(&gf.to_le_bytes());
                        b_p.extend_from_slice(&bf.to_le_bytes());
                    }
                }
                out.put_slice(&g_p);
                out.put_slice(&b_p);
                3
            }
            BandRequest::SarRgb { bands_1based, .. } => {
                let p0 = get_plane(bands_1based[0]);
                let p1 = get_plane(bands_1based[1]);
                let mut g_p = Vec::with_capacity(npix * 4);
                let mut b_p = Vec::with_capacity(npix * 4);
                for i in 0..npix {
                    let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                    let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                    out.put_slice(&vv.to_le_bytes());
                    g_p.extend_from_slice(&vh.to_le_bytes());
                    b_p.extend_from_slice(&(vv - vh).to_le_bytes());
                }
                out.put_slice(&g_p);
                out.put_slice(&b_p);
                3
            }
            BandRequest::CustomExpr { prog, .. } => {
                if let Some(outs) = custom_expr_halo_outs.as_deref() {
                    for &v in &outs[0][..npix] {
                        out.put_slice(&v.to_le_bytes());
                    }
                } else {
                    let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                    let mut vals = [0.0f32; 16];
                    let k = p_refs.len().min(16);
                    for i in 0..npix {
                        if expr_valid_mask.as_ref().is_some_and(|m| !m[i]) {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            continue;
                        }
                        for j in 0..k {
                            vals[j] = p_refs[j][i];
                        }
                        out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                    }
                }
                1
            }
            BandRequest::CustomExprRgb { progs, .. } => {
                if let Some(outs) = custom_expr_halo_outs.as_deref() {
                    for ch_plane in outs {
                        for &v in &ch_plane[..npix] {
                            out.put_slice(&v.to_le_bytes());
                        }
                    }
                } else {
                    for (c_idx, prog) in progs.iter().enumerate() {
                        let p_refs: Vec<&[f32]> =
                            prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                        let mut vals = [0.0f32; 16];
                        let k = p_refs.len().min(16);
                        for i in 0..npix {
                            if expr_rgb_masks[c_idx].as_ref().is_some_and(|m| !m[i]) {
                                out.put_slice(&f32::NAN.to_le_bytes());
                                continue;
                            }
                            for j in 0..k {
                                vals[j] = p_refs[j][i];
                            }
                            out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                        }
                    }
                }
                3
            }
            BandRequest::CustomExprMulti { progs } => {
                if let Some(outs) = custom_expr_halo_outs.as_deref() {
                    for p_plane in outs {
                        for &v in &p_plane[..npix] {
                            out.put_slice(&v.to_le_bytes());
                        }
                    }
                } else {
                    for (p_idx, prog) in progs.iter().enumerate() {
                        let p_refs: Vec<&[f32]> =
                            prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                        let mut vals = [0.0f32; 16];
                        let k = p_refs.len().min(16);
                        for i in 0..npix {
                            if expr_multi_masks
                                .get(p_idx)
                                .and_then(|m| m.as_ref())
                                .is_some_and(|m| !m[i])
                            {
                                out.put_slice(&f32::NAN.to_le_bytes());
                                continue;
                            }
                            for j in 0..k {
                                vals[j] = p_refs[j][i];
                            }
                            out.put_slice(&prog.eval(&vals[..k]).to_le_bytes());
                        }
                    }
                }
                progs.len().max(1)
            }
            BandRequest::MultiBand { bands_1based } => {
                for &b1 in bands_1based {
                    for &v in get_plane(b1) {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
                bands_1based.len().max(1)
            }
            BandRequest::Speckle { .. } => {
                let outs = speckle_outputs.as_deref().unwrap_or(&[]);
                for plane in outs {
                    for &v in &plane[..npix] {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
                outs.len().max(1)
            }
            BandRequest::Complex { band_1based, .. } => {
                for &v in get_plane(*band_1based) {
                    out.put_slice(&v.to_le_bytes());
                }
                1
            }
            BandRequest::ComplexCoherence { .. } => {
                for &v in speckle_outputs
                    .as_deref()
                    .and_then(|s| s.first())
                    .map(|p| &p[..npix])
                    .unwrap_or(&[])
                {
                    out.put_slice(&v.to_le_bytes());
                }
                1
            }
            BandRequest::Pansharpen { .. } => unreachable!("handled by render_pansharpen_strips"),
        };
        let raw = out.freeze();
        if format == OutputFormat::Npy {
            return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                raw,
                nb,
                h as u32,
                w as u32,
                return_mask,
            ));
        }
        return Ok(raw);
    }

    let cf_single_lut: Option<[u8; 256]> = if custom_lut.is_none()
        && matches!(
            bands,
            BandRequest::Single { .. }
                | BandRequest::Complex { .. }
                | BandRequest::ComplexCoherence { .. }
                | BandRequest::Dem { .. }
                | BandRequest::CustomExpr { .. }
                | BandRequest::Spectral { .. }
                | BandRequest::Speckle { .. }
        )
    {
        color_formula.map(|cf| {
            let mut t = [0u8; 256];
            for i in 0..256 {
                let mut px = [i as u8, i as u8, i as u8, 255];
                cf.apply_buffer_in_place(&mut px, 4);
                t[i] = px[0];
            }
            t
        })
    } else {
        None
    };
    let map_color = |v: f32, rmin: f32, inv: f32, default_cmap: ColormapName| -> [u8; 4] {
        if let Some(cmap) = custom_lut {
            cmap.lookup(v, rmin, inv)
        } else {
            let mut idx = ((v - rmin) * inv).clamp(0.0, 255.0) as usize;
            if let Some(ref cf_lut) = cf_single_lut {
                idx = cf_lut[idx] as usize;
            }
            let [r, g, b] = default_cmap.lut().rgb[idx];
            [r, g, b, 255]
        }
    };

    let mut rgba = vec![0u8; npix * 4];
    match bands {
        BandRequest::Single {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
        }
        | BandRequest::Complex {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
            for (i, &v) in get_plane(*band_1based).iter().enumerate() {
                if !v.is_nan() {
                    let c = map_color(v, *rescale_min, inv, *colormap);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        }
        BandRequest::ComplexCoherence {
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            let p = speckle_outputs
                .as_deref()
                .and_then(|s| s.first())
                .map(|p| &p[..npix])
                .unwrap_or(&[]);
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
            for (i, &v) in p.iter().enumerate() {
                if !v.is_nan() {
                    let c = map_color(v, *rescale_min, inv, *colormap);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        }
        BandRequest::Dem {
            band_1based,
            rescale: (rescale_min, rescale_max),
            colormap,
            ..
        } => {
            if let Some(ref srgba) = dem_shaded_rgba {
                rgba.copy_from_slice(srgba);
            } else {
                let p = dem_derived.as_deref().unwrap_or_else(|| get_plane(*band_1based));
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*rescale_min, *rescale_max);
                for (i, &v) in p.iter().enumerate() {
                    if !v.is_nan() {
                        let c = map_color(v, *rescale_min, inv, *colormap);
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                    }
                }
            }
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = get_plane(bands_1based[0]);
            let p1 = get_plane(bands_1based[1]);
            let p2 = get_plane(bands_1based[2]);
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            for i in 0..npix {
                let (v0, v1, v2) = (p0[i], p1[i], p2[i]);
                if !(v0.is_nan() && v1.is_nan() && v2.is_nan()) {
                    let v0 = if v0.is_nan() { 0.0 } else { v0 };
                    let v1 = if v1.is_nan() { 0.0 } else { v1 };
                    let v2 = if v2.is_nan() { 0.0 } else { v2 };
                    rgba[i * 4] = ((v0 - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((v1 - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((v2 - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        BandRequest::Terrain {
            band_1based,
            algorithm,
            ..
        } => {
            for (i, &v) in terrain_plane(*band_1based).iter().enumerate() {
                if !v.is_nan() {
                    let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, v);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
        BandRequest::Spectral {
            bands_1based,
            expr,
            rescale,
            colormap,
        } => {
            let nb = expr.required_bands();
            let planes: Vec<&[f32]> = bands_1based[..nb].iter().map(|&b| get_plane(b)).collect();
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
            let mut vals = [0.0f32; 4];
            for i in 0..npix {
                let mut nan = false;
                for j in 0..nb {
                    let v = planes[j][i];
                    if v.is_nan() {
                        nan = true;
                        break;
                    }
                    vals[j] = v;
                }
                if !nan {
                    let out_v = expr.eval_slice(&vals[..nb]);
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            }
        }
        BandRequest::LuptonRgb {
            bands_1based,
            params,
        } => {
            let p0 = get_plane(bands_1based[0]);
            let p1 = get_plane(bands_1based[1]);
            let p2 = get_plane(bands_1based[2]);
            if custom_lut.is_none()
                && let Some(gpu) = engine.gpu.as_deref()
                && let Some(bytes) = gpu.try_eval_lupton_rgb_planes(
                    [p0, p1, p2],
                    w,
                    h,
                    params,
                    format,
                    color_formula,
                    return_mask,
                )
            {
                engine
                    .stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(bytes);
            }
            for i in 0..npix {
                let (r, g, b) = (p0[i], p1[i], p2[i]);
                if r.is_finite() || g.is_finite() || b.is_finite() {
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    );
                    rgba[i * 4] = ru;
                    rgba[i * 4 + 1] = gu;
                    rgba[i * 4 + 2] = bu;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = get_plane(bands_1based[0]);
            let p1 = get_plane(bands_1based[1]);
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            for i in 0..npix {
                let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
                let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
                if !vv.is_nan() && !vh.is_nan() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = (((vv - vh) - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
            if let Some(outs) = custom_expr_halo_outs.as_deref() {
                for (i, &out_v) in outs[0][..npix].iter().enumerate() {
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            } else {
                let p_refs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
                let mut vals = [0.0f32; 16];
                let k = p_refs.len().min(16);
                for i in 0..npix {
                    if expr_valid_mask.as_ref().is_some_and(|m| !m[i]) {
                        continue;
                    }
                    for j in 0..k {
                        vals[j] = p_refs[j][i];
                    }
                    let out_v = prog.eval(&vals[..k]);
                    if !out_v.is_nan() {
                        rgba[i * 4..i * 4 + 4]
                            .copy_from_slice(&map_color(out_v, rescale.0, inv, *colormap));
                    }
                }
            }
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            if let Some(outs) = custom_expr_halo_outs.as_deref() {
                for i in 0..npix {
                    let ch = [outs[0][i], outs[1][i], outs[2][i]];
                    if !(ch[0].is_nan() || ch[1].is_nan() || ch[2].is_nan()) {
                        rgba[i * 4] = ((ch[0] - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] =
                            ((ch[1] - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] =
                            ((ch[2] - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                }
            } else {
                let p_refs: [Vec<&[f32]>; 3] = [
                    progs[0].used_bands.iter().map(|&b| get_plane(b)).collect(),
                    progs[1].used_bands.iter().map(|&b| get_plane(b)).collect(),
                    progs[2].used_bands.iter().map(|&b| get_plane(b)).collect(),
                ];
                let mut vals = [0.0f32; 16];
                for i in 0..npix {
                    let mut ch = [f32::NAN; 3];
                    for c in 0..3 {
                        if expr_rgb_masks[c].as_ref().is_some_and(|m| !m[i]) {
                            ch[c] = f32::NAN;
                            break;
                        }
                        let k = p_refs[c].len().min(16);
                        for j in 0..k {
                            vals[j] = p_refs[c][j][i];
                        }
                        ch[c] = progs[c].eval(&vals[..k]);
                    }
                    if !(ch[0].is_nan() || ch[1].is_nan() || ch[2].is_nan()) {
                        rgba[i * 4] = ((ch[0] - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] =
                            ((ch[1] - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] =
                            ((ch[2] - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
        }
        BandRequest::CustomExprMulti { progs } => {
            return Err(EngineError::BadRequest(format!(
                "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                progs.len()
            )));
        }
        BandRequest::MultiBand { bands_1based } => {
            return Err(EngineError::BadRequest(format!(
                "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                bands_1based.len()
            )));
        }
        BandRequest::Speckle {
            rescale_min,
            rescale_max,
            colormap,
            ..
        } => {
            let outs = speckle_outputs.as_deref().unwrap_or(&[]);
            if outs.len() == 1 {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]);
                for (i, &v) in outs[0][..npix].iter().enumerate() {
                    if !v.is_nan() {
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&map_color(v, rescale_min[0], inv, *colormap));
                    }
                }
            } else if outs.len() >= 3 {
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                for i in 0..npix {
                    let (r, g, b) = (outs[0][i], outs[1][i], outs[2][i]);
                    if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                        rgba[i * 4] = if r.is_nan() { 0 } else { ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8 };
                        rgba[i * 4 + 1] = if g.is_nan() { 0 } else { ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8 };
                        rgba[i * 4 + 2] = if b.is_nan() { 0 } else { ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8 };
                        rgba[i * 4 + 3] = 255;
                    }
                }
            } else {
                return Err(EngineError::BadRequest(format!(
                    "unsupported band count {} for visual speckle image output (expected 1 or 3; use expression=sar_rgb, .tif, or .npy)",
                    outs.len()
                )));
            }
        }
        BandRequest::Pansharpen { .. } => unreachable!("handled by render_pansharpen_strips"),
    }
    if cf_single_lut.is_none()
        && let Some(cf) = color_formula
    {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

#[allow(clippy::too_many_arguments)]
async fn try_render_pansharpen_gpu(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    asset_bands: Option<&[u16]>,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16; 5],
    band_count: u8,
    params: &cogzilla_kernel::PansharpenParams,
    ms_resample: ResampleMode,
    pan_resample: ResampleMode,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    format: OutputFormat,
    nodata_override: Option<f32>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Option<Bytes>, EngineError> {
    let Some(gpu) = engine.gpu.as_deref() else {
        return Ok(None);
    };
    let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
    if !is_float
        && !matches!(
            format,
            OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba
        )
    {
        return Ok(None);
    }

    let count = usize::from(band_count);
    let ms_count = count.saturating_sub(1);
    let ms_slot_cogs: Vec<Arc<OpenedCog>> = bands_1based[..ms_count]
        .iter()
        .map(|&b1| cogs[(b1 - 1) as usize].clone())
        .collect();
    let ms_src_bands: Vec<u16> = bands_1based[..ms_count]
        .iter()
        .map(|&b1| {
            asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1)
        })
        .collect();
    let all_ms_same_cog = ms_slot_cogs
        .iter()
        .all(|c| Arc::ptr_eq(c, &ms_slot_cogs[0]));
    let ms_cogs: Vec<Arc<OpenedCog>> = if all_ms_same_cog {
        vec![ms_slot_cogs[0].clone()]
    } else if crate::engine::cogs_share_base_grid(&ms_slot_cogs) {
        ms_slot_cogs
    } else {
        return Ok(None);
    };

    let pan_b1 = bands_1based[count - 1];
    let pan_cogs = [cogs[(pan_b1 - 1) as usize].clone()];
    let pan_src_band = [asset_bands
        .and_then(|ab| ab.get((pan_b1 - 1) as usize).copied())
        .unwrap_or(1)];

    let (ms_grid_opt, pan_grid_opt) = tokio::try_join!(
        resolve_cog_grid_for_bbox(
            engine,
            &ms_cogs,
            &ms_src_bands,
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            ms_resample,
            return_mask,
        ),
        resolve_cog_grid_for_bbox(
            engine,
            &pan_cogs,
            &pan_src_band,
            eff_bbox,
            eff_crs,
            w,
            h,
            poly_mask,
            pan_resample,
            return_mask,
        ),
    )?;
    let (Some(ms_grid), Some(pan_grid)) = (ms_grid_opt, pan_grid_opt) else {
        return Ok(None);
    };
    if ms_grid.widen_kernel || pan_grid.widen_kernel {
        return Ok(None);
    }

    let ms_refs: Vec<_> = (0..ms_count)
        .map(|slot| ms_grid.band_source_refs(slot, nodata_override, unscale))
        .collect();
    let ms_srcs: Vec<cogzilla_kernel::BandSource<'_>> = ms_refs
        .iter()
        .map(|(refs, sc, off)| {
            cogzilla_kernel::BandSource::new(
                ms_grid.ifd_width,
                ms_grid.ifd_height,
                ms_grid.ifd_tile_width,
                ms_grid.ifd_tile_height,
                ms_grid.tx0,
                ms_grid.ty0,
                ms_grid.grid_w,
                ms_grid.grid_h,
                refs,
            )
            .with_nodata_override(nodata_override)
            .with_scale_offset(*sc, *off)
        })
        .collect();
    let (pan_refs, pan_sc, pan_off) = pan_grid.band_source_refs(0, nodata_override, unscale);
    let pan_src = cogzilla_kernel::BandSource::new(
        pan_grid.ifd_width,
        pan_grid.ifd_height,
        pan_grid.ifd_tile_width,
        pan_grid.ifd_tile_height,
        pan_grid.tx0,
        pan_grid.ty0,
        pan_grid.grid_w,
        pan_grid.grid_h,
        &pan_refs,
    )
    .with_nodata_override(nodata_override)
    .with_scale_offset(pan_sc, pan_off);

    let ms_cache_key = if ms_grid.single_cog {
        crate::gpu_backend::GpuBackend::multiband_key(
            ms_grid.primary_id,
            ms_grid.gpu_ifd_idx,
            &ms_src_bands,
            &ms_srcs,
        )
    } else {
        None
    };

    let Some(bytes) = gpu.try_render_pansharpen_dual(
        ms_cache_key,
        ms_grid.coord_map.as_gpu_source(w, h),
        &ms_srcs,
        pan_grid.primary_id,
        pan_grid.gpu_ifd_idx,
        pan_src_band[0].saturating_sub(1),
        pan_grid.coord_map.as_gpu_source(w, h),
        &pan_src,
        params,
        ms_resample,
        pan_resample,
        rescale_min,
        rescale_max,
        format,
        color_formula,
        return_mask,
    ) else {
        return Ok(None);
    };

    engine
        .stats
        .gpu_dispatches
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if format == OutputFormat::Npy {
        return Ok(Some(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            bytes,
            3,
            h as u32,
            w as u32,
            return_mask,
        )));
    }
    Ok(Some(bytes))
}

#[allow(clippy::too_many_arguments)]
async fn render_pansharpen_strips(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    asset_bands: Option<&[u16]>,
    eff_bbox: [f64; 4],
    eff_crs: &cogzilla_proj::CrsModel,
    w: usize,
    h: usize,
    poly_mask: Option<&PolygonMask>,
    bands_1based: &[u16; 5],
    band_count: u8,
    params: &cogzilla_kernel::PansharpenParams,
    ms_resample: ResampleMode,
    pan_resample: ResampleMode,
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    format: OutputFormat,
    nodata_override: Option<f32>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    if let Some(bytes) = try_render_pansharpen_gpu(
        engine,
        cogs,
        asset_bands,
        eff_bbox,
        eff_crs,
        w,
        h,
        poly_mask,
        bands_1based,
        band_count,
        params,
        ms_resample,
        pan_resample,
        rescale_min,
        rescale_max,
        format,
        nodata_override,
        color_formula,
        return_mask,
        unscale,
    )
    .await?
    {
        return Ok(bytes);
    }
    let count = usize::from(band_count);
    let mut eff_params = *params;
    if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm
        && eff_params.hpm_ratio < 1.0
        && cogs.len() >= count
    {
        let ms_cog = &cogs[usize::from(bands_1based[0].saturating_sub(1)).min(cogs.len() - 1)];
        let pan_cog =
            &cogs[usize::from(bands_1based[count - 1].saturating_sub(1)).min(cogs.len() - 1)];
        let ms_ifd = ms_cog.index.full_res();
        let pan_ifd = pan_cog.index.full_res();
        if (ms_cog.index.geo_keys.projected_cs_type, ms_cog.index.geo_keys.geographic_type)
            == (pan_cog.index.geo_keys.projected_cs_type, pan_cog.index.geo_keys.geographic_type)
        {
            let (ms_rx, ms_ry) = ms_ifd.pixel_resolution();
            let (pan_rx, pan_ry) = pan_ifd.pixel_resolution();
            let ms_g = 0.5 * (ms_rx + ms_ry);
            let pan_g = 0.5 * (pan_rx + pan_ry);
            if ms_g.is_finite() && pan_g.is_finite() && pan_g > 0.0 && ms_g >= pan_g {
                eff_params = eff_params.with_hpm_ratio((ms_g / pan_g) as f32);
            }
        }
    }
    let halo = eff_params.hpm_halo();
    let strip_h = if w.saturating_mul(h) > 512 * 512 { 256 } else { h };
    let dlx = (eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64);
    let dly = (eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64);
    let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
    let inv = [
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
    ];

    let npix = w * h;
    let mut out_r_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut out_g_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut out_b_plane = if is_float { vec![0.0f32; npix] } else { Vec::new() };
    let mut rgba = if is_float { Vec::new() } else { vec![0u8; npix * 4] };

    let mut row_r = vec![0.0f32; w];
    let mut row_g = vec![0.0f32; w];
    let mut row_b = vec![0.0f32; w];
    let mut hpm_r_strip = Vec::new();
    let mut hpm_g_strip = Vec::new();
    let mut hpm_b_strip = Vec::new();

    let bytes_to_f32s = |raw: &[u8], expected: usize| -> Vec<f32> {
        let mut vals = vec![f32::NAN; expected];
        for (dst, chunk) in vals.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        vals
    };

    for row0 in (0..h).step_by(strip_h) {
        let sh = (h - row0).min(strip_h);
        let strip_px = w * sh;
        let sub_ymax = eff_bbox[3] - (row0 as f64) * dly;
        let sub_ymin = if row0 + sh == h {
            eff_bbox[1]
        } else {
            eff_bbox[3] - ((row0 + sh) as f64) * dly
        };
        let sub_bbox = [eff_bbox[0], sub_ymin, eff_bbox[2], sub_ymax];

        let mut band_strips: Vec<Vec<f32>> = Vec::with_capacity(count);
        for (slot_idx, &b1) in bands_1based[..count].iter().enumerate() {
            let single_cog = [cogs[(b1 - 1) as usize].clone()];
            let src_band = asset_bands
                .and_then(|ab| ab.get((b1 - 1) as usize).copied())
                .unwrap_or(1);
            let single_band = BandRequest::Single {
                band_1based: src_band,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            };
            let is_pan = slot_idx + 1 == count;
            let slot_resample = if is_pan { pan_resample } else { ms_resample };
            let (slot_bbox, slot_w, slot_h, slot_poly) = if is_pan && halo > 0 {
                let pad_bbox = [
                    sub_bbox[0] - (halo as f64) * dlx,
                    sub_bbox[1] - (halo as f64) * dly,
                    sub_bbox[2] + (halo as f64) * dlx,
                    sub_bbox[3] + (halo as f64) * dly,
                ];
                (pad_bbox, w + 2 * halo, sh + 2 * halo, None)
            } else {
                (sub_bbox, w, sh, poly_mask)
            };
            let raw = Box::pin(render_bbox_impl_with_ortho(
                engine,
                &single_cog,
                slot_bbox,
                eff_crs,
                false,
                slot_w as u32,
                slot_h as u32,
                slot_poly,
                &single_band,
                slot_resample,
                OutputFormat::RawF32,
                nodata_override,
                None,
                None,
                return_mask,
                unscale,
                &crate::ortho::OrthoOptions::default(),
            ))
            .await?;
            band_strips.push(bytes_to_f32s(&raw, slot_w * slot_h));
        }

        let nir_strip = (count == 5).then(|| band_strips[3].as_slice());
        let pan_strip = band_strips[count - 1].as_slice();
        if eff_params.method == cogzilla_kernel::PansharpenMethod::Hpm {
            hpm_r_strip.resize(strip_px, 0.0);
            hpm_g_strip.resize(strip_px, 0.0);
            hpm_b_strip.resize(strip_px, 0.0);
            cogzilla_kernel::pansharpen_hpm_strip(
                &band_strips[0],
                &band_strips[1],
                &band_strips[2],
                nir_strip,
                pan_strip,
                w,
                sh,
                halo,
                &eff_params,
                &mut hpm_r_strip[..strip_px],
                &mut hpm_g_strip[..strip_px],
                &mut hpm_b_strip[..strip_px],
            );
            if is_float {
                let dst_off = row0 * w;
                out_r_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_r_strip[..strip_px]);
                out_g_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_g_strip[..strip_px]);
                out_b_plane[dst_off..dst_off + strip_px].copy_from_slice(&hpm_b_strip[..strip_px]);
            } else {
                let dst_off = row0 * w;
                for i in 0..strip_px {
                    let (ro, go, bo) = (hpm_r_strip[i], hpm_g_strip[i], hpm_b_strip[i]);
                    if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                        let px = (dst_off + i) * 4;
                        rgba[px] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[px + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[px + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[px + 3] = 255;
                    }
                }
            }
        } else {
            for sy in 0..sh {
                let s_off = sy * w;
                let dst_off = (row0 + sy) * w;
                cogzilla_kernel::pansharpen_scanline(
                    &band_strips[0][s_off..s_off + w],
                    &band_strips[1][s_off..s_off + w],
                    &band_strips[2][s_off..s_off + w],
                    nir_strip.map(|n| &n[s_off..s_off + w]),
                    &pan_strip[s_off..s_off + w],
                    &eff_params,
                    &mut row_r,
                    &mut row_g,
                    &mut row_b,
                );
                if is_float {
                    out_r_plane[dst_off..dst_off + w].copy_from_slice(&row_r);
                    out_g_plane[dst_off..dst_off + w].copy_from_slice(&row_g);
                    out_b_plane[dst_off..dst_off + w].copy_from_slice(&row_b);
                } else {
                    for x in 0..w {
                        let (ro, go, bo) = (row_r[x], row_g[x], row_b[x]);
                        if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                            let px = (dst_off + x) * 4;
                            rgba[px] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            rgba[px + 1] = ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            rgba[px + 2] = ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            rgba[px + 3] = 255;
                        }
                    }
                }
            }
        }
    }

    if is_float {
        let mut out = BytesMut::with_capacity(npix * 12);
        for &v in &out_r_plane {
            out.put_slice(&v.to_le_bytes());
        }
        for &v in &out_g_plane {
            out.put_slice(&v.to_le_bytes());
        }
        for &v in &out_b_plane {
            out.put_slice(&v.to_le_bytes());
        }
        let raw = out.freeze();
        if format == OutputFormat::Npy {
            return Ok(cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
                raw,
                3,
                h as u32,
                w as u32,
                return_mask,
            ));
        }
        return Ok(raw);
    }

    if let Some(cf) = color_formula {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, return_mask))
}

