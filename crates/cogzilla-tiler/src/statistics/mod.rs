//! COG and polygon-masked band statistics computation (CPU + GPU fast paths).

mod cpu;
mod expr;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod options;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod options;
mod polygon_mask;
mod resampled;
mod tiles;

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{render_wgs84_bbox_stats_with_ortho, render_wgs84_bbox_with_ortho};
use crate::block_store::CogBlockStore;
use crate::cog::BandRequest;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::geo::native_bbox_dims_in_crs;

use self::cpu::{CpuStatsParams, compute_statistics_cpu};
use self::polygon_mask::{
    StridedTileMaskParams, build_tile_polygon_mask, build_tile_polygon_mask_strided,
    tile_probe_outside_polygon,
};
use self::resampled::{ResampledStatsParams, compute_resampled_statistics, polygon_window_dims};
use self::tiles::StatsTiles;

/// Estimate peak transient working memory (bytes) for `PolygonMask::rasterize_all_touched_bits`:
/// `N` bytes bool mask + (`24*N + 8*H` bytes exact-coverage & scanline scratch when polygons are
/// present, or `N.div_ceil(8)` packed bitset words while `bools` is live).
pub(crate) fn estimate_all_touched_burn_bytes(w: usize, h: usize, has_polygons: bool) -> Option<u64> {
    let n = cogzilla_raster::checked_working_bytes(&[w, h])?;
    if has_polygons {
        let cov_and_scratch = n.checked_mul(24)?;
        let row_scratch = (h as u64).checked_mul(8)?;
        n.checked_add(cov_and_scratch)?.checked_add(row_scratch)
    } else {
        n.checked_add(n.div_ceil(8))
    }
}

/// TiTiler-compatible `/cog/statistics` computed from the finest overview whose target window
/// fits within `max_size` (for `POST /statistics` with a polygon, sized to the polygon's pixel
/// window rather than the whole raster so small polygons sample at full native resolution).
/// When the coarsest IFD still exceeds `max_size` (e.g. an overview-less GeoTIFF), stride-decimates
/// by `step = ceil(win_max_dim / max_size)` so memory and I/O stay bounded to `<= max_size^2` samples.
pub async fn compute_statistics_with_options<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    compute_statistics_with_options_and_ortho(
        engine,
        cog,
        max_size,
        poly_mask,
        unscale,
        nodata_override,
        opts,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_statistics_with_options_and_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    max_size: u32,
    poly_mask: Option<&PolygonMask>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    if let Some(ref bidx) = opts.bidx {
        let count = cog.index.full_res().samples_per_pixel;
        for &b in bidx {
            if b == 0 || b > count {
                return Err(TilerError::band_out_of_range(
                    usize::from(b),
                    usize::from(count),
                ));
            }
        }
    }
    if let Some(ref exprs) = opts.expressions {
        let count = cog.index.full_res().samples_per_pixel;
        for (_, prog) in exprs {
            for &b in &prog.used_bands {
                if b == 0 || b > count {
                    return Err(TilerError::BadRequest(format!(
                        "expression references band {b} out of range (dataset has {count} bands)"
                    )));
                }
            }
        }
    }
    const MAX_STATS_BLOCKS: usize = 512;
    const MAX_STATS_MASK_TILES: usize = 65_536;
    let crs = if poly_mask.is_none() && !cog.index.is_georeferenced {
        cogzilla_proj::CrsModel::Geographic
    } else {
        engine.get_or_build_crs(cog)?
    };
    let rpc_ctx = if poly_mask.is_some() {
        crate::ortho::resolve_cog_rpc(cog, ortho)?
    } else {
        None
    };
    if let Some(pm) = poly_mask {
        let explicit_dims = opts.width.is_some() || opts.height.is_some();
        if rpc_ctx.is_none()
            && (pm.is_empty() || !explicit_dims)
            && let Some(exact) = crate::zonal_native::compute_native_exact_polygon_stats(
                engine,
                cog,
                &crs,
                pm,
                max_size,
                unscale,
                nodata_override,
                opts,
            )
            .await?
        {
            return Ok(exact);
        }
        let full = cog.index.full_res();
        let count = full.samples_per_pixel;
        // Pad degenerate zero-span axes (e.g. Point or axis-aligned LineString) by half a source pixel.
        let mut eff_bbox = pm.bbox;
        if (eff_bbox[2] - eff_bbox[0]).abs() < 1e-12 || (eff_bbox[3] - eff_bbox[1]).abs() < 1e-12 {
            let cx = 0.5 * (eff_bbox[0] + eff_bbox[2]);
            let cy = 0.5 * (eff_bbox[1] + eff_bbox[3]);
            let (dlon, dlat) = if let Some(ref resolved) = rpc_ctx {
                let (rx0, ry0) = resolved.model.nominal_deg_per_px();
                (rx0.max(1e-6), ry0.max(1e-6))
            } else if let Some(crs_to_px) = full.pixel_to_crs.invert() {
                let (sx, sy) = crs.from_lonlat_deg(cx, cy);
                let (col, row) = crs_to_px.forward(sx, sy);
                let (sx1, sy1) = full.pixel_to_crs.forward(col + 1.0, row + 1.0);
                let (lo1, la1) = crs.to_lonlat_deg(sx1, sy1);
                ((lo1 - cx).abs().max(1e-6), (la1 - cy).abs().max(1e-6))
            } else {
                (1e-5, 1e-5)
            };
            if (eff_bbox[2] - eff_bbox[0]).abs() < 1e-12 {
                eff_bbox[0] = cx - 0.5 * dlon;
                eff_bbox[2] = cx + 0.5 * dlon;
            }
            if (eff_bbox[3] - eff_bbox[1]).abs() < 1e-12 {
                eff_bbox[1] = cy - 0.5 * dlat;
                eff_bbox[3] = cy + 0.5 * dlat;
            }
        }
        let (nat_w, nat_h) = if let Some(ref resolved) = rpc_ctx {
            let (rx0, ry0) = resolved.model.nominal_deg_per_px();
            let dx = (eff_bbox[2] - eff_bbox[0]).abs();
            let dy = (eff_bbox[3] - eff_bbox[1]).abs();
            (
                (dx / rx0.max(1e-12)).round().clamp(1.0, 4096.0) as u32,
                (dy / ry0.max(1e-12)).round().clamp(1.0, 4096.0) as u32,
            )
        } else {
            native_bbox_dims_in_crs(
                full,
                &crs,
                &cogzilla_proj::CrsModel::Geographic,
                eff_bbox,
                eff_bbox,
            )
        };
        let (out_w, out_h) = match (opts.width, opts.height) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (Some(w), None) => {
                let w = w.clamp(1, 4096);
                let h = ((nat_h as f64 / nat_w.max(1) as f64) * w as f64)
                    .round()
                    .clamp(1.0, 4096.0) as u32;
                (w, h)
            }
            (None, Some(h)) => {
                let h = h.clamp(1, 4096);
                let w = ((nat_w as f64 / nat_h.max(1) as f64) * h as f64)
                    .round()
                    .clamp(1.0, 4096.0) as u32;
                (w, h)
            }
            (None, None) => {
                let cap = if opts.max_size_explicit && max_size > 0 {
                    max_size.clamp(1, 4096)
                } else {
                    4096
                };
                if nat_w.max(nat_h) <= cap {
                    (nat_w.max(1), nat_h.max(1))
                } else if nat_w >= nat_h {
                    let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
                        .round()
                        .clamp(1.0, 4096.0) as u32;
                    (cap, h)
                } else {
                    let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
                        .round()
                        .clamp(1.0, 4096.0) as u32;
                    (w, cap)
                }
            }
        };
        let cogs = [cog.clone()];
        let n_px = (out_w as usize) * (out_h as usize);
        // When we fell back from native exact stats because explicit `max_size > 0` required
        // downsampling, run exact analytical coverage on the `max_size`-capped WGS84 grid so
        // `area`, `length`, `category_areas`, and FeatureCollection schemas stay 100% consistent.
        if !explicit_dims {
            // Reserve retained rendered band planes + exact-grid coverage (24 B/px) upfront (#1755).
            let est_bands = opts
                .expressions
                .as_ref()
                .map(|e| e.len())
                .or_else(|| opts.bidx.as_ref().map(|b| b.len()))
                .unwrap_or(count as usize)
                .max(1);
            let poly_est = cogzilla_raster::checked_working_bytes(&[n_px, est_bands, 4])
                .and_then(|b| b.checked_add((n_px as u64).saturating_mul(24)))
                .unwrap_or(u64::MAX);
            let _poly_lease = if poly_est >= crate::context::WORKING_MEM_RESERVE_THRESHOLD {
                engine.working_mem.try_acquire_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsPolygonPlanes,
                    poly_est,
                )?
            } else {
                cogzilla_raster::WorkingMemoryLease::inert()
            };
            let mut rendered: Vec<(String, String, Vec<f32>)> = Vec::new();
            let grid_opts = if let Some(ref exprs) = opts.expressions {
                let expr_dtype = exprs.first().map(|(desc, _)| {
                    HistDtype::for_expression(
                        desc,
                        HistDtype::for_sample_type(full.sample_type, unscale),
                    )
                });
                for (i, (desc, prog)) in exprs.iter().enumerate() {
                    let bands = BandRequest::CustomExpr {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    };
                    let raw = match render_wgs84_bbox_with_ortho(
                        engine,
                        &cogs,
                        eff_bbox,
                        out_w,
                        out_h,
                        None,
                        &bands,
                        ResampleMode::Nearest,
                        OutputFormat::RawF32,
                        nodata_override,
                        None,
                        None,
                        true,
                        unscale,
                        ortho,
                    )
                    .await
                    {
                        Ok(b) => b,
                        Err(TilerError::NotFound(_)) => Bytes::new(),
                        Err(e) => return Err(e),
                    };
                    let mut pixels: Vec<f32> = raw
                        .chunks_exact(4)
                        .take(n_px)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if pixels.len() < n_px {
                        pixels.resize(n_px, f32::NAN);
                    }
                    rendered.push((format!("b{}", i + 1), desc.clone(), pixels));
                }
                StatsOptions {
                    hist_dtype: opts.hist_dtype.or(expr_dtype),
                    ..opts.clone()
                }
            } else {
                let alpha_idx = cogzilla_codec::alpha_channel_index(count as usize, &full.extra_samples);
                let sel_bands: Vec<u16> = match &opts.bidx {
                    Some(b) if !b.is_empty() => b.clone(),
                    _ => (1..=count)
                        .filter(|&b| Some((b - 1) as usize) != alpha_idx)
                        .collect(),
                };
                for chunk in sel_bands.chunks(15) {
                    let bands_req = if chunk.len() == 1 {
                        BandRequest::Single {
                            band_1based: chunk[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        BandRequest::MultiBand {
                            bands_1based: chunk.to_vec(),
                        }
                    };
                    let raw = match render_wgs84_bbox_with_ortho(
                        engine,
                        &cogs,
                        eff_bbox,
                        out_w,
                        out_h,
                        None,
                        &bands_req,
                        ResampleMode::Nearest,
                        OutputFormat::RawF32,
                        nodata_override,
                        None,
                        None,
                        true,
                        unscale,
                        ortho,
                    )
                    .await
                    {
                        Ok(b) => b,
                        Err(TilerError::NotFound(_)) => Bytes::new(),
                        Err(e) => return Err(e),
                    };
                    for (ci, &b1) in chunk.iter().enumerate() {
                        let start = ci * n_px * 4;
                        let end = (start + n_px * 4).min(raw.len());
                        let slice = if start < end { &raw[start..end] } else { &[] };
                        let mut pixels: Vec<f32> = slice
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        if pixels.len() < n_px {
                            pixels.resize(n_px, f32::NAN);
                        }
                        let desc = cog
                            .index
                            .band_descriptions
                            .get((b1 - 1) as usize)
                            .map(String::as_str)
                            .filter(|s| !s.is_empty())
                            .map(String::from)
                            .unwrap_or_else(|| format!("b{b1}"));
                        rendered.push((format!("b{b1}"), desc, pixels));
                    }
                }
                StatsOptions {
                    hist_dtype: opts
                        .hist_dtype
                        .or(Some(HistDtype::for_sample_type(full.sample_type, unscale))),
                    ..opts.clone()
                }
            };
            let plane_refs: Vec<(&str, &str, &[f32])> = rendered
                .iter()
                .map(|(k, d, p)| (k.as_str(), d.as_str(), p.as_slice()))
                .collect();
            return Ok(cogzilla_zonal::compute_exact_grid_polygon_stats(
                &plane_refs,
                eff_bbox,
                out_w as usize,
                out_h as usize,
                pm,
                &grid_opts,
            )?);
        }
        // Reserve actual rasterization peak (`N` bool mask + `24*N + 8*H` coverage & scratch)
        // scoped strictly to the burn so the lease releases before subsequent bbox renders (#1904).
        let feature_covered_px = {
            let burn_bytes = estimate_all_touched_burn_bytes(
                out_w as usize,
                out_h as usize,
                !pm.polygons.is_empty(),
            )
            .ok_or_else(|| {
                TilerError::Work(engine.working_mem.reject_too_large_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsCoverage,
                    u64::MAX,
                ))
            })?;
            let _burn_lease = if burn_bytes >= crate::context::WORKING_MEM_RESERVE_THRESHOLD {
                engine.working_mem.try_acquire_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsCoverage,
                    burn_bytes,
                )?
            } else {
                cogzilla_raster::WorkingMemoryLease::inert()
            };
            pm.rasterize_all_touched_bits(
                out_w as usize,
                out_h as usize,
                eff_bbox,
                &cogzilla_proj::CrsModel::Geographic,
            )
            .1
        };
        let patch_valid_percent = |mut stat: serde_json::Value| -> serde_json::Value {
            if feature_covered_px > 0
                && let Some(obj) = stat.as_object_mut()
                && let Some(vp) = obj.get("valid_pixels").and_then(|v| v.as_f64())
            {
                let pct = ((vp / feature_covered_px as f64) * 100.0).min(100.0);
                obj.insert(
                    "valid_percent".into(),
                    serde_json::json!((pct * 100.0).round() / 100.0),
                );
            }
            stat
        };
        let mut out = serde_json::Map::new();
        if let Some(ref exprs) = opts.expressions {
            for (i, (desc, prog)) in exprs.iter().enumerate() {
                let bands = BandRequest::CustomExpr {
                    prog: prog.clone(),
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let expr_opts = StatsOptions {
                    hist_dtype: opts.hist_dtype.or(Some(HistDtype::for_expression(
                        desc,
                        HistDtype::for_sample_type(full.sample_type, unscale),
                    ))),
                    ..opts.clone()
                };
                let stat = match render_wgs84_bbox_stats_with_ortho(
                    engine,
                    &cogs,
                    eff_bbox,
                    out_w,
                    out_h,
                    Some(pm),
                    &bands,
                    ResampleMode::Nearest,
                    nodata_override,
                    unscale,
                    desc,
                    &expr_opts,
                    ortho,
                )
                .await
                {
                    Ok(v) => v,
                    Err(TilerError::NotFound(_)) => {
                        compute_f32_band_stats_with_context(engine, &[], desc, &expr_opts)
                    }
                    Err(e) => return Err(e),
                };
                out.insert(format!("b{}", i + 1), patch_valid_percent(stat));
            }
            return Ok(serde_json::Value::Object(out));
        }
        let alpha_idx = cogzilla_codec::alpha_channel_index(count as usize, &full.extra_samples);
        let sel_bands: Vec<u16> = match &opts.bidx {
            Some(b) if !b.is_empty() => b.clone(),
            _ => (1..=count)
                .filter(|&b| Some((b - 1) as usize) != alpha_idx)
                .collect(),
        };
        // Plain bands: numpy builds the histogram's edges in the band's own type.
        let band_opts = StatsOptions {
            hist_dtype: opts
                .hist_dtype
                .or(Some(HistDtype::for_sample_type(full.sample_type, unscale))),
            ..opts.clone()
        };
        for chunk in sel_bands.chunks(15) {
            if chunk.len() == 1 {
                let b1 = chunk[0];
                let bands_req = BandRequest::Single {
                    band_1based: b1,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let desc = cog
                    .index
                    .band_descriptions
                    .get((b1 - 1) as usize)
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("b{b1}"));
                let stat = match render_wgs84_bbox_stats_with_ortho(
                    engine,
                    &cogs,
                    eff_bbox,
                    out_w,
                    out_h,
                    Some(pm),
                    &bands_req,
                    ResampleMode::Nearest,
                    nodata_override,
                    unscale,
                    &desc,
                    &band_opts,
                    ortho,
                )
                .await
                {
                    Ok(v) => v,
                    Err(TilerError::NotFound(_)) => {
                        compute_f32_band_stats_with_context(engine, &[], &desc, &band_opts)
                    }
                    Err(e) => return Err(e),
                };
                out.insert(format!("b{b1}"), patch_valid_percent(stat));
                continue;
            }
            let bands_req = BandRequest::MultiBand {
                bands_1based: chunk.to_vec(),
            };
            let raw = match render_wgs84_bbox_with_ortho(
                engine,
                &cogs,
                eff_bbox,
                out_w,
                out_h,
                Some(pm),
                &bands_req,
                ResampleMode::Nearest,
                OutputFormat::RawF32,
                nodata_override,
                None,
                None,
                true,
                unscale,
                ortho,
            )
            .await
            {
                Ok(b) => b,
                Err(TilerError::NotFound(_)) => Bytes::new(),
                Err(e) => return Err(e),
            };
            for (ci, &b1) in chunk.iter().enumerate() {
                let start = ci * n_px * 4;
                let end = (start + n_px * 4).min(raw.len());
                let slice = if start < end { &raw[start..end] } else { &[] };
                let pixels: Vec<f32> = slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let desc = cog
                    .index
                    .band_descriptions
                    .get((b1 - 1) as usize)
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("b{b1}"));
                out.insert(
                    format!("b{b1}"),
                    patch_valid_percent(compute_f32_band_stats_with_context(
                        engine, &pixels, &desc, &band_opts,
                    )),
                );
            }
        }
        return Ok(serde_json::Value::Object(out));
    }
    let max_size = max_size.max(1);
    let (ifd_idx, step, sample_dims, total_pixels, poly_win_pixels) = if let Some(pm) = poly_mask {
        let mut idx = cog.index.ifds.len() - 1;
        let mut win_w = cog.index.ifds[idx].width;
        let mut win_h = cog.index.ifds[idx].height;
        let mut win_max_dim = win_w.max(win_h);
        for (i, ifd) in cog.index.ifds.iter().enumerate() {
            let (ww, wh, intersects) = polygon_window_dims(ifd, &crs, pm.bbox);
            let dim = ww.max(wh);
            let ifd_tiles = (ifd.tiles_across as usize).saturating_mul(ifd.tiles_down as usize);
            if intersects && dim <= max_size && ifd_tiles <= MAX_STATS_MASK_TILES {
                idx = i;
                win_w = ww;
                win_h = wh;
                win_max_dim = dim;
                break;
            }
            win_w = ww;
            win_h = wh;
            win_max_dim = dim;
        }
        let ifd = &cog.index.ifds[idx];
        let step = win_max_dim.div_ceil(max_size).max(1) as usize;
        let total = if step > 1 {
            (ifd.width as usize).div_ceil(step) * (ifd.height as usize).div_ceil(step)
        } else {
            (ifd.width as usize) * (ifd.height as usize)
        };
        let est_w = (win_w.saturating_add(ifd.tile_width).min(ifd.width) as usize).div_ceil(step);
        let est_h = (win_h.saturating_add(ifd.tile_height).min(ifd.height) as usize).div_ceil(step);
        (idx, step, None, total, est_w.saturating_mul(est_h))
    } else {
        // Unmasked full-image statistics: match rio-tiler's exact `max_size` target dimensions
        // and select the coarsest IFD that is >= target dimensions (falling back to IFD 0).
        let full = cog.index.full_res();
        let (out_w, out_h) = match (opts.width, opts.height) {
            (Some(w), Some(h)) => (w.clamp(1, 4096) as usize, h.clamp(1, 4096) as usize),
            (Some(w), None) => {
                let w = w.clamp(1, 4096) as usize;
                let h = ((full.height as f64 / full.width.max(1) as f64) * w as f64)
                    .round()
                    .clamp(1.0, 4096.0) as usize;
                (w, h)
            }
            (None, Some(h)) => {
                let h = h.clamp(1, 4096) as usize;
                let w = ((full.width as f64 / full.height.max(1) as f64) * h as f64)
                    .round()
                    .clamp(1.0, 4096.0) as usize;
                (w, h)
            }
            (None, None) => {
                if full.width.max(full.height) <= max_size {
                    (full.width as usize, full.height as usize)
                } else if full.width >= full.height {
                    let h = ((full.height as f64 / full.width as f64) * max_size as f64)
                        .round()
                        .max(1.0) as usize;
                    (max_size as usize, h)
                } else {
                    let w = ((full.width as f64 / full.height as f64) * max_size as f64)
                        .round()
                        .max(1.0) as usize;
                    (w, max_size as usize)
                }
            }
        };
        let mut idx = 0usize;
        for (i, ifd) in cog.index.ifds.iter().enumerate() {
            if (ifd.width as usize) >= out_w && (ifd.height as usize) >= out_h {
                idx = i;
            }
        }
        let ifd = &cog.index.ifds[idx];
        let dims = if (ifd.width as usize) == out_w && (ifd.height as usize) == out_h {
            None
        } else {
            Some((out_w, out_h))
        };
        if dims.is_some() && opts.resample != ResampleMode::Nearest {
            return compute_resampled_statistics(
                engine,
                &ResampledStatsParams {
                    cog,
                    crs: &crs,
                    out_w,
                    out_h,
                    unscale,
                    nodata_override,
                    opts,
                },
            )
            .await;
        }
        (idx, 1usize, dims, out_w * out_h, 0usize)
    };
    let ifd = &cog.index.ifds[ifd_idx];
    let count = ifd.samples_per_pixel as usize;

    let n_tiles = (ifd.tiles_across as usize).saturating_mul(ifd.tiles_down as usize);
    let (sample_has_tx, sample_has_ty): (Option<Vec<bool>>, Option<Vec<bool>>) =
        if let Some((ow, oh)) = sample_dims {
            let mut has_tx = vec![false; ifd.tiles_across as usize];
            let mut has_ty = vec![false; ifd.tiles_down as usize];
            for px in 0..ow {
                let col = (((px as f64 + 0.5) * (ifd.width as f64) / (ow as f64)).floor() as u32)
                    .min(ifd.width - 1);
                let tx = (col / ifd.tile_width) as usize;
                if let Some(slot) = has_tx.get_mut(tx) {
                    *slot = true;
                }
            }
            for py in 0..oh {
                let row = (((py as f64 + 0.5) * (ifd.height as f64) / (oh as f64)).floor() as u32)
                    .min(ifd.height - 1);
                let ty = (row / ifd.tile_height) as usize;
                if let Some(slot) = has_ty.get_mut(ty) {
                    *slot = true;
                }
            }
            (Some(has_tx), Some(has_ty))
        } else {
            (None, None)
        };
    let tile_has_strided_sample = |tx: u32, ty: u32, x_max: usize, y_max: usize| -> bool {
        if let (Some(has_tx), Some(has_ty)) = (&sample_has_tx, &sample_has_ty) {
            return has_tx.get(tx as usize).copied().unwrap_or(false)
                && has_ty.get(ty as usize).copied().unwrap_or(false);
        }
        if step == 1 {
            return true;
        }
        let x0_tile = (tx * ifd.tile_width) as usize;
        let y0_tile = (ty * ifd.tile_height) as usize;
        let lx0 = (step - (x0_tile % step)) % step;
        let ly0 = (step - (y0_tile % step)) % step;
        lx0 < x_max && ly0 < y_max
    };

    type TileMaskList = Vec<Option<Vec<u8>>>;
    let (tile_masks, mask_total_pixels): (Option<TileMaskList>, usize) =
        if let Some(pm) = poly_mask {
            pm.check_work_budget(poly_win_pixels)?;
            if n_tiles > MAX_STATS_MASK_TILES {
                return Err(TilerError::BadRequest(format!(
                    "statistics IFD tile count ({n_tiles}) exceeds polygon mask limit ({MAX_STATS_MASK_TILES})"
                )));
            }
            let build_masks = {
                let ifd = ifd.clone();
                let crs = crs.clone();
                let pm = pm.clone();
                move || -> Result<(Option<TileMaskList>, usize), TilerError> {
                    let mut masks = Vec::with_capacity(n_tiles);
                    let mut inside_total = 0usize;
                    let mut active_blocks = 0usize;
                    let mut tested_pixels = 0usize;
                    for ty in 0..ifd.tiles_down {
                        for tx in 0..ifd.tiles_across {
                            let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
                            let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;
                            let has_sample = if step == 1 {
                                true
                            } else {
                                let x0_tile = (tx * ifd.tile_width) as usize;
                                let y0_tile = (ty * ifd.tile_height) as usize;
                                let lx0 = (step - (x0_tile % step)) % step;
                                let ly0 = (step - (y0_tile % step)) % step;
                                lx0 < x_max && ly0 < y_max
                            };
                            if !has_sample
                                || tile_probe_outside_polygon(&ifd, &crs, &pm, tx, ty, x_max, y_max)
                            {
                                masks.push(None);
                                continue;
                            }
                            let tile_px = if step > 1 {
                                x_max.div_ceil(step).saturating_mul(y_max.div_ceil(step))
                            } else {
                                x_max.saturating_mul(y_max)
                            };
                            tested_pixels = tested_pixels.saturating_add(tile_px);
                            pm.check_work_budget(tested_pixels)?;
                            let built = if step > 1 {
                                let x0_tile = (tx * ifd.tile_width) as usize;
                                let y0_tile = (ty * ifd.tile_height) as usize;
                                let lx0 = (step - (x0_tile % step)) % step;
                                let ly0 = (step - (y0_tile % step)) % step;
                                build_tile_polygon_mask_strided(&StridedTileMaskParams {
                                    ifd: &ifd,
                                    crs: &crs,
                                    pm: &pm,
                                    tx,
                                    ty,
                                    x_max,
                                    y_max,
                                    lx0,
                                    ly0,
                                    step,
                                })
                            } else {
                                build_tile_polygon_mask(&ifd, &crs, &pm, tx, ty, x_max, y_max)
                            };
                            if let Some((bits, inside)) = built {
                                active_blocks += 1;
                                if active_blocks > MAX_STATS_BLOCKS {
                                    return Err(TilerError::BadRequest(format!(
                                        "statistics request exceeds maximum block limit ({MAX_STATS_BLOCKS})"
                                    )));
                                }
                                inside_total += inside;
                                masks.push(Some(bits));
                            } else {
                                masks.push(None);
                            }
                        }
                    }
                    Ok((Some(masks), inside_total))
                }
            };
            if n_tiles >= 4 || total_pixels >= 65_536 {
                engine.run_heavy_cpu(build_masks).await?
            } else {
                build_masks()?
            }
        } else {
            (None, 0)
        };

    let fetched = match ifd.planar_config {
        PlanarConfig::Chunky => {
            let mut indices = Vec::with_capacity(n_tiles.min(MAX_STATS_MASK_TILES));
            let mut active_blocks = 0usize;
            for ty in 0..ifd.tiles_down {
                for tx in 0..ifd.tiles_across {
                    let ti = (ty * ifd.tiles_across + tx) as usize;
                    let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
                    let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;
                    if !tile_has_strided_sample(tx, ty, x_max, y_max) {
                        indices.push(None);
                        continue;
                    }
                    if let Some(ref masks) = tile_masks
                        && masks[ti].is_none() {
                            indices.push(None);
                            continue;
                        }
                    active_blocks += 1;
                    if active_blocks > MAX_STATS_BLOCKS {
                        return Err(TilerError::BadRequest(format!(
                            "statistics request exceeds maximum block limit ({MAX_STATS_BLOCKS})"
                        )));
                    }
                    indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                }
            }
            let block_px = (ifd.tile_width as usize).saturating_mul(ifd.tile_height as usize);
            let elem_b = ifd.sample_type.bytes_per_sample().max(1);
            let stats_est = cogzilla_raster::checked_working_bytes(&[
                active_blocks,
                block_px,
                count.max(1),
                elem_b,
            ])
            .ok_or_else(|| {
                TilerError::Work(engine.working_mem.reject_too_large_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsChunkyBlocks,
                    u64::MAX,
                ))
            })?;
            let stats_lease = if stats_est > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
                engine.working_mem.try_acquire_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsChunkyBlocks,
                    stats_est,
                )?
            } else {
                cogzilla_raster::WorkingMemoryLease::inert()
            };
            let tiles = engine.get_blocks(cog, ifd_idx, &indices).await?;
            crate::work::Admitted::with_lease(
                StatsTiles::Chunky {
                    tiles,
                    tile_masks,
                    mask_total_pixels,
                },
                stats_lease,
            )
        }
        PlanarConfig::Planar => {
            // Only fetch and decode bands actually referenced by `?expression=` or `?bidx=`.
            let needed_bands: Vec<bool> = if let Some(ref exprs) = opts.expressions
                && !exprs.is_empty()
            {
                let mut mask = vec![false; count];
                for (_, prog) in exprs {
                    for &b1 in &prog.used_bands {
                        if let Some(slot) = mask.get_mut((b1.saturating_sub(1)) as usize) {
                            *slot = true;
                        }
                    }
                }
                mask
            } else if let Some(ref bidx) = opts.bidx
                && !bidx.is_empty()
            {
                let mut mask = vec![false; count];
                for &b1 in bidx {
                    if let Some(slot) = mask.get_mut((b1.saturating_sub(1)) as usize) {
                        *slot = true;
                    }
                }
                mask
            } else {
                vec![true; count]
            };

            // Coalesce all `count * n_tiles` band-plane block indices into one concurrent
            // `get_blocks` batch instead of `count` sequential remote round trips.
            let mut all_indices =
                Vec::with_capacity(count.saturating_mul(n_tiles).min(MAX_STATS_MASK_TILES));
            let mut active_blocks = 0usize;
            for (b, &need_b) in needed_bands.iter().enumerate().take(count) {
                if !need_b {
                    all_indices.resize(all_indices.len() + n_tiles, None);
                    continue;
                }
                for ty in 0..ifd.tiles_down {
                    for tx in 0..ifd.tiles_across {
                        let ti = (ty * ifd.tiles_across + tx) as usize;
                        let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
                        let y_max =
                            (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;
                        if !tile_has_strided_sample(tx, ty, x_max, y_max) {
                            all_indices.push(None);
                            continue;
                        }
                        if let Some(ref masks) = tile_masks
                            && masks[ti].is_none() {
                                all_indices.push(None);
                                continue;
                            }
                        active_blocks += 1;
                        if active_blocks > MAX_STATS_BLOCKS {
                            return Err(TilerError::BadRequest(format!(
                                "statistics request exceeds maximum block limit ({MAX_STATS_BLOCKS})"
                            )));
                        }
                        all_indices.push(Some(ifd.tile_index(tx, ty, b as u16) as u32));
                    }
                }
            }
            let block_px = (ifd.tile_width as usize).saturating_mul(ifd.tile_height as usize);
            let elem_b = ifd.sample_type.bytes_per_sample().max(1);
            let stats_est =
                cogzilla_raster::checked_working_bytes(&[active_blocks, block_px, elem_b])
                    .ok_or_else(|| {
                        TilerError::Work(engine.working_mem.reject_too_large_at(
                            cogzilla_raster::WorkingMemorySite::StatisticsPlanarBlocks,
                            u64::MAX,
                        ))
                    })?;
            let stats_lease = if stats_est > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
                engine.working_mem.try_acquire_at(
                    cogzilla_raster::WorkingMemorySite::StatisticsPlanarBlocks,
                    stats_est,
                )?
            } else {
                cogzilla_raster::WorkingMemoryLease::inert()
            };
            let mut flat = engine.get_blocks(cog, ifd_idx, &all_indices).await?;
            let mut band_tiles = Vec::with_capacity(count);
            for _ in 0..count {
                let tail = flat.split_off(n_tiles);
                band_tiles.push(flat);
                flat = tail;
            }
            crate::work::Admitted::with_lease(
                StatsTiles::Planar {
                    band_tiles,
                    tile_masks,
                    mask_total_pixels,
                },
                stats_lease,
            )
        }
    };

    // Offload large (>256x256) statistics accumulation/Quickselect to bounded spawn_blocking so
    // heavy analytics requests never stall Tokio's async I/O reactor on mixed workloads.
    // The `WorkingMemoryLease` inside `fetched` stays held for the entire CPU computation (#1842).
    if total_pixels > 256 * 256 {
        let cog_owned = cog.clone();
        let pm_owned = poly_mask.cloned();
        let opts_owned = opts.clone();
        let gpu_owned = engine.gpu.clone();
        let val = engine
            .run_heavy_cpu(move || {
                let (tiles, _stats_lease) = fetched.into_parts();
                compute_statistics_cpu(
                    &CpuStatsParams {
                        cog: &cog_owned,
                        ifd_idx,
                        poly_mask: pm_owned.as_ref(),
                        unscale,
                        nodata_override,
                        step,
                        sample_dims,
                        opts: &opts_owned,
                        gpu: gpu_owned.as_deref(),
                    },
                    tiles,
                )
            })
            .await;
        Ok(val)
    } else {
        let (tiles, _stats_lease) = fetched.into_parts();
        Ok(compute_statistics_cpu(
            &CpuStatsParams {
                cog,
                ifd_idx,
                poly_mask,
                unscale,
                nodata_override,
                step,
                sample_dims,
                opts,
                gpu: engine.gpu.as_deref(),
            },
            tiles,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_kernel::ExprProgram;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
    };
    use cogzilla_zonal::StatsOptions;

    use crate::cog::TilerContext;
    use crate::error::TilerError;

    use super::compute_statistics_with_options;

    async fn open_f32_cog(
        uri: &str,
        w: u32,
        h: u32,
        vals: &[f32],
        nodata: Option<&str>,
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, w as f64, h as f64],
            epsg: 4326,
        };
        let bytes = write_geotiff(&spec, |buf| buf.extend_from_slice(&raw)).to_vec();
        let store = MemoryByteStore::new();
        store.insert(uri, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(uri).await.unwrap();
        (ctx, cog)
    }

    async fn open_u8_cog(
        uri: &str,
        w: u32,
        h: u32,
        vals: &[u8],
        nodata: Option<&str>,
    ) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::U8,
            sample_format_tag: false,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, w as f64, h as f64],
            epsg: 4326,
        };
        let bytes = write_geotiff(&spec, |buf| buf.extend_from_slice(vals)).to_vec();
        let store = MemoryByteStore::new();
        store.insert(uri, bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog(uri).await.unwrap();
        (ctx, cog)
    }

    #[tokio::test]
    async fn statistics_min_max_mean_std_and_percentiles_accuracy() {
        // 4x4 raster with exact values 1..=16:
        // sum = 136, mean = 8.5, population variance = 21.25, std = sqrt(21.25) ≈ 4.6097722
        let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let (ctx, cog) = open_f32_cog("mem://stats_ramp.tif", 4, 4, &vals, None).await;
        let opts = StatsOptions {
            percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            ..StatsOptions::default()
        };

        let json = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts)
            .await
            .unwrap();
        let b1 = &json["b1"];

        assert_eq!(b1["min"].as_f64(), Some(1.0));
        assert_eq!(b1["max"].as_f64(), Some(16.0));
        assert!((b1["mean"].as_f64().unwrap() - 8.5).abs() < 1e-5);
        assert!((b1["std"].as_f64().unwrap() - 21.25_f64.sqrt()).abs() < 1e-4);
        // rio-tiler quantile_rank: ceil(q * n) - 1 -> for 1..=16, 50% is lower middle (8.0)
        assert!((b1["median"].as_f64().unwrap() - 8.0).abs() < 1e-5);
        assert!((b1["sum"].as_f64().unwrap() - 136.0).abs() < 1e-5);
        assert_eq!(b1["valid_pixels"].as_u64(), Some(16));
        assert_eq!(b1["masked_pixels"].as_u64(), Some(0));
        assert!((b1["valid_percent"].as_f64().unwrap() - 100.0).abs() < 1e-5);

        assert!((b1["percentile_0"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!((b1["percentile_25"].as_f64().unwrap() - 4.0).abs() < 1e-5);
        assert!((b1["percentile_50"].as_f64().unwrap() - 8.0).abs() < 1e-5);
        assert!((b1["percentile_75"].as_f64().unwrap() - 12.0).abs() < 1e-5);
        assert!((b1["percentile_100"].as_f64().unwrap() - 16.0).abs() < 1e-5);
    }

    #[tokio::test]
    async fn statistics_histogram_bins_edges_and_range() {
        // 16 values: four each in [0, 10), [10, 20), [20, 30), [30, 40]
        let vals: Vec<f32> = vec![
            1.0, 2.0, 5.0, 9.0, //
            11.0, 12.0, 15.0, 19.0, //
            21.0, 22.0, 25.0, 29.0, //
            31.0, 32.0, 35.0, 40.0, //
        ];
        let (ctx, cog) = open_f32_cog("mem://stats_hist.tif", 4, 4, &vals, None).await;

        // Explicit histogram_bins + histogram_range
        let opts_range = StatsOptions {
            histogram_bins: 4,
            histogram_range: Some((0.0, 40.0)),
            ..StatsOptions::default()
        };
        let json =
            compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_range)
                .await
                .unwrap();
        let hist = json["b1"]["histogram"].as_array().expect("histogram [counts, edges]");
        assert_eq!(hist.len(), 2);
        let counts: Vec<u64> = hist[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let edges: Vec<f64> = hist[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(counts, vec![4, 4, 4, 4]);
        assert_eq!(edges.len(), 5);
        assert!((edges[0] - 0.0).abs() < 1e-6);
        assert!((edges[4] - 40.0).abs() < 1e-6);

        // Custom non-uniform histogram_edges: [0, 10, 30, 40] -> counts [4, 8, 4]
        let opts_edges = StatsOptions {
            histogram_edges: Some(vec![0.0, 10.0, 30.0, 40.0]),
            ..StatsOptions::default()
        };
        let json_e =
            compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_edges)
                .await
                .unwrap();
        let hist_e = json_e["b1"]["histogram"].as_array().unwrap();
        let counts_e: Vec<u64> = hist_e[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(counts_e, vec![4, 8, 4]);
    }

    #[tokio::test]
    async fn statistics_nodata_exclusion_and_all_nodata_handling() {
        // Partial nodata (-9999): 8 masked, 8 valid (4x 10.0, 4x 30.0 => mean=20, std=10)
        let partial: Vec<f32> = vec![
            -9999.0, -9999.0, -9999.0, -9999.0, //
            -9999.0, -9999.0, -9999.0, -9999.0, //
            10.0, 10.0, 10.0, 10.0, //
            30.0, 30.0, 30.0, 30.0, //
        ];
        let (ctx, cog) =
            open_f32_cog("mem://stats_partial_nd.tif", 4, 4, &partial, Some("-9999")).await;
        let json = compute_statistics_with_options(
            &ctx,
            &cog,
            1024,
            None,
            false,
            None,
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert_eq!(b1["valid_pixels"].as_u64(), Some(8));
        assert_eq!(b1["masked_pixels"].as_u64(), Some(8));
        assert!((b1["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-5);
        assert_eq!(b1["min"].as_f64(), Some(10.0));
        assert_eq!(b1["max"].as_f64(), Some(30.0));
        assert!((b1["mean"].as_f64().unwrap() - 20.0).abs() < 1e-5);
        assert!((b1["std"].as_f64().unwrap() - 10.0).abs() < 1e-5);

        // All-nodata raster: 0 valid, 16 masked, valid_percent == 0.0
        let all_nd = vec![-9999.0f32; 16];
        let (ctx_nd, cog_nd) =
            open_f32_cog("mem://stats_all_nd.tif", 4, 4, &all_nd, Some("-9999")).await;
        let json_nd = compute_statistics_with_options(
            &ctx_nd,
            &cog_nd,
            1024,
            None,
            false,
            None,
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        let b1_nd = &json_nd["b1"];
        assert_eq!(b1_nd["valid_pixels"].as_u64(), Some(0));
        assert_eq!(b1_nd["masked_pixels"].as_u64(), Some(16));
        assert_eq!(b1_nd["valid_percent"].as_f64(), Some(0.0));
        assert!(b1_nd["min"].is_null());
        assert!(b1_nd["max"].is_null());
        assert!(b1_nd["mean"].is_null());
    }

    #[tokio::test]
    async fn statistics_categorical_vs_continuous_and_category_filter() {
        // 4x4 uint8: 1 (x5), 2 (x7), 5 (x4)
        let vals: Vec<u8> = vec![
            1, 1, 1, 1, //
            1, 2, 2, 2, //
            2, 2, 2, 2, //
            5, 5, 5, 5, //
        ];
        let (ctx, cog) = open_u8_cog("mem://stats_cat.tif", 4, 4, &vals, None).await;

        // Continuous mode: no categories map, continuous histogram [[counts], [edges]]
        let cont = compute_statistics_with_options(
            &ctx,
            &cog,
            1024,
            None,
            false,
            None,
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        assert!(cont["b1"].get("categories").is_none());
        assert_eq!(cont["b1"]["histogram"].as_array().unwrap().len(), 2);

        // Categorical mode: categories map has exact counts for 1, 2, 5
        let cat_opts = StatsOptions {
            categorical: true,
            ..StatsOptions::default()
        };
        let cat = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &cat_opts)
            .await
            .unwrap();
        let cats = cat["b1"]["categories"].as_object().expect("categories object");
        assert_eq!(cats.get("1").and_then(|v| v.as_u64()), Some(5));
        assert_eq!(cats.get("2").and_then(|v| v.as_u64()), Some(7));
        assert_eq!(cats.get("5").and_then(|v| v.as_u64()), Some(4));

        // Categorical mode with explicit `categories` filter restricts reported keys
        let filtered_opts = StatsOptions {
            categorical: true,
            categories: Some(vec![1.0, 5.0]),
            ..StatsOptions::default()
        };
        let filtered =
            compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &filtered_opts)
                .await
                .unwrap();
        let fcats = filtered["b1"]["categories"].as_object().unwrap();
        assert_eq!(fcats.len(), 2);
        assert_eq!(fcats.get("1").and_then(|v| v.as_u64()), Some(5));
        assert_eq!(fcats.get("5").and_then(|v| v.as_u64()), Some(4));
        assert!(!fcats.contains_key("2"));
    }

    #[tokio::test]
    async fn statistics_rejects_out_of_range_bidx_and_expression_bands() {
        let vals = vec![1.0f32; 16];
        let (ctx, cog) = open_f32_cog("mem://stats_oob_bidx.tif", 4, 4, &vals, None).await;

        for bad_bidx in [vec![0u16], vec![2u16]] {
            let opts = StatsOptions {
                bidx: Some(bad_bidx),
                ..StatsOptions::default()
            };
            let err = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts)
                .await
                .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
        }

        let prog = ExprProgram::compile("b1 + b2").unwrap();
        let opts_expr = StatsOptions {
            expressions: Some(vec![("b1 + b2".to_string(), prog)]),
            ..StatsOptions::default()
        };
        let err =
            compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_expr)
                .await
                .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn statistics_native_f64_unscale_preserves_f64_scale_offset_precision_1698() {
        use cogzilla_tiff::tags::*;

        // Cancellation case: raw = 2^24, scale = 1 + 2^-24, offset = -2^24.
        // In f64: 2^24 * (1 + 2^-24) - 2^24 == 1.0 exactly.
        // If scale is rounded to f32: (1 + 2^-24) as f32 == 1.0, producing 0.0!
        let raw_val = 16_777_216.0_f64; // 2^24
        let scale_f64 = 1.0_f64 + 1.0_f64 / 16_777_216.0_f64; // 1 + 2^-24
        let offset_f64 = -16_777_216.0_f64; // -2^24
        assert_eq!(scale_f64 as f32, 1.0_f32);
        assert_eq!(raw_val * scale_f64 + offset_f64, 1.0_f64);

        let xml = format!(
            "<GDALMetadata>\
             <Item name=\"SCALE\" sample=\"0\">{scale_f64:.17}</Item>\
             <Item name=\"OFFSET\" sample=\"0\">{offset_f64:.17}</Item>\
             </GDALMetadata>\0"
        );
        let raw_bytes: Vec<u8> = vec![raw_val; 4 * 4]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();

        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let n_entries: u16 = 15;
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();
        let data_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(&raw_bytes);
        let scale_off = (ifd_end + extra.len()) as u32;
        for v in [1.0f64, 1.0, 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let tie_off = (ifd_end + extra.len()) as u32;
        for v in [0.0f64, 0.0, 0.0, 0.0, 4.0, 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gkd_off = (ifd_end + extra.len()) as u32;
        for v in [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let xml_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(xml.as_bytes());

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 64),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, raw_bytes.len() as u32),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3),
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_off),
            (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 12, gkd_off),
            (TAG_GDAL_METADATA, TYPE_ASCII, xml.len() as u32, xml_off),
        ];
        entries.sort_by_key(|e| e.0);
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&typ.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&extra);

        let store = MemoryByteStore::new();
        store.insert("mem://stats_f64_cancel_1698.tif", tiff);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://stats_f64_cancel_1698.tif").await.unwrap();

        let json = compute_statistics_with_options(
            &ctx,
            &cog,
            1024,
            None,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .unwrap();
        let b1 = &json["b1"];
        assert_eq!(b1["min"].as_f64(), Some(1.0));
        assert_eq!(b1["max"].as_f64(), Some(1.0));
        assert_eq!(b1["mean"].as_f64(), Some(1.0));
        assert_eq!(b1["sum"].as_f64(), Some(16.0));
    }

    #[tokio::test]
    async fn explicit_dims_polygon_burn_reserves_actual_peak_and_scopes_lease_1904() {
        use super::estimate_all_touched_burn_bytes;
        use cogzilla_raster::{SampleType, WorkError, WorkingMemoryBudget};
        use cogzilla_zonal::{PolygonMask, zones::ZoneGeometry};

        // 1024x1024 explicit-dims burn allocates N (1 MiB bool mask) + 24*N + 8*H (~24 MiB)
        // ≈ 25 MiB (previously under-charged as N/8 = 128 KiB).
        let est = estimate_all_touched_burn_bytes(1024, 1024, true).unwrap();
        assert_eq!(est, 25 * 1024 * 1024 + 8 * 1024);

        let raw: Vec<u8> = vec![42.0f32; 16 * 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tif = cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: 16,
                height: 16,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: cogzilla_tiff::geotiff::GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let poly = ZoneGeometry::Polygon(vec![vec![
            [-9.8, 40.2],
            [-9.2, 40.2],
            [-9.2, 40.8],
            [-9.8, 40.8],
            [-9.8, 40.2],
        ]]);
        let (pm, _) = PolygonMask::from_zone_geometry_in_crs(&poly, None).unwrap();
        let explicit_opts = StatsOptions {
            width: Some(1024),
            height: Some(1024),
            ..StatsOptions::default()
        };

        // 1. Oversized (16 MiB budget < 25 MiB burn peak) -> WorkError::TooLarge.
        let store1 = MemoryByteStore::new();
        store1.insert("mem://burn.tif", tif.clone());
        let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
        let ctx1 = TilerContext::new(store1, 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight));
        let cog1 = ctx1.open_cog("mem://burn.tif").await.unwrap();
        let err = compute_statistics_with_options(
            &ctx1,
            &cog1,
            1024,
            Some(&pm),
            false,
            None,
            &explicit_opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge for 25 MiB explicit-dims burn on 16 MiB budget, got {err:?}"
        );
        assert_eq!(tight.snapshot().live_bytes, 0);

        // 2. Contended (32 MiB budget with 12 MiB held -> 20 MiB free < 25 MiB) -> WorkError::Busy.
        let store2 = MemoryByteStore::new();
        store2.insert("mem://burn.tif", tif);
        let shared = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
        let ctx2 = TilerContext::new(store2, 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared));
        let cog2 = ctx2.open_cog("mem://burn.tif").await.unwrap();
        let held = shared.try_acquire(12 * 1024 * 1024).unwrap();
        let err_busy = compute_statistics_with_options(
            &ctx2,
            &cog2,
            1024,
            Some(&pm),
            false,
            None,
            &explicit_opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_busy, TilerError::Work(WorkError::Busy { .. })),
            "expected WorkError::Busy when headroom is contended, got {err_busy:?}"
        );

        // 3. Releasing contention allows the burn to succeed and drop its scoped lease cleanly.
        drop(held);
        let ok = compute_statistics_with_options(
            &ctx2,
            &cog2,
            1024,
            Some(&pm),
            false,
            None,
            &explicit_opts,
        )
        .await
        .unwrap();
        assert!((ok["b1"]["mean"].as_f64().unwrap() - 42.0).abs() < 1e-4);
        assert_eq!(shared.snapshot().live_bytes, 0);
    }
}
