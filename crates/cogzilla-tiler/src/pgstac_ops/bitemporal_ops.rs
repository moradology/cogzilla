//! Multi-window temporal mosaic compositing (raster & point) for pgSTAC routes.

use std::sync::Arc;

use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;
use serde_json::Value;

use crate::bbox::render_crs_bbox_with_ortho;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;
use crate::mosaic::bitemporal::{
    PointWindowAcc, RasterWindowAcc, WindowByteLimits, eval_temporal_window_planes,
    eval_temporal_window_point,
};
use crate::ortho::OrthoOptions;
use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
use crate::stac::EpochFootprintMode;

use super::warp_math::{AssetSpec, MAX_HELD_BYTES, MAX_WORKING_BYTES, asset_bands};

/// Pre-resolved scenes for one temporal window (`t1`..`t4`).
#[derive(Debug)]
pub struct TemporalWindowScenes {
    pub selection: Selection,
    /// `(item_name, asset_hrefs)` in search order.
    pub scenes: Vec<(String, Vec<String>)>,
}

/// Parameters for [`composite_windows_raster`].
#[derive(Debug)]
pub struct TemporalRasterParams<'a> {
    pub assets: &'a [AssetSpec],
    pub asset_names: &'a [String],
    pub bidx: &'a [u16],
    pub expr_raw: &'a str,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub quality_expr: Option<&'a str>,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub bbox: [f64; 4],
    pub dst_crs: &'a CrsModel,
    pub dst_epsg: u16,
    pub out_w: u32,
    pub out_h: u32,
    pub poly_mask: Option<&'a PolygonMask>,
    pub max_scenes_per_tile: usize,
}

/// Composite each temporal window over `bbox` in `dst_crs` and evaluate `expr_raw` across epochs.
pub async fn composite_windows_raster<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    p: &TemporalRasterParams<'_>,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    reads_whole: impl Fn(&RenderStyle, SampleType) -> bool,
) -> Result<(Selected, Vec<String>, Vec<String>), TilerError> {
    crate::mosaic::bitemporal::validate_window_quality_expr(
        windows.iter().map(|w| w.selection),
        p.quality_expr,
    )?;
    let out_w = p.out_w.clamp(1, 4096);
    let out_h = p.out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);
    let limits = WindowByteLimits {
        working: if !tiler.working_mem_configured {
            MAX_WORKING_BYTES / n_epochs
        } else {
            usize::MAX
        },
        held: MAX_HELD_BYTES / n_epochs,
    };

    let mut per_window: Vec<Option<Selected<f64>>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();

    let mut lease = tiler.working_mem.try_acquire(0)?;
    let mut retained = 0u64;
    for (w_idx, win) in windows.iter().enumerate() {
        let mut acc = RasterWindowAcc::new(win.selection, p.quality_expr, total_px, limits);

        'scene: for (scene_i, (item_label, hrefs)) in win.scenes.iter().take(p.max_scenes_per_tile).enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            if p.assets.is_empty() || hrefs.len() != p.assets.len() {
                continue;
            }
            let mut cogs = Vec::with_capacity(hrefs.len());
            for h in hrefs {
                cogs.push(tiler.open_cog(h).await.map(|c| tiler.store.with_nodata(&c, p.nodata))?);
            }
            let same_crs = cogs[0].index.geo_keys.projected_cs_type == Some(p.dst_epsg)
                || (p.dst_epsg == 4326 && cogs[0].index.geo_keys.projected_cs_type.is_none());
            let resample = if same_crs { p.resampling } else { p.reproject };

            // Preflight planned scene band count against per-window working budget BEFORE
            // rendering any asset into `scene_bytes` (#1689).
            let planned_scene_nb: usize = p
                .assets
                .iter()
                .zip(&cogs)
                .map(|(spec, cog)| {
                    if let Some(ref idx) = spec.indexes {
                        idx.len()
                    } else if !p.bidx.is_empty() {
                        p.bidx.len()
                    } else {
                        (cog.index.full_res().samples_per_pixel as usize).max(1)
                    }
                })
                .sum();
            acc.check_planned_bands(planned_scene_nb)?;
            let fold = cogzilla_kernel::pixel_selection::Fold::<f64>::working_bytes(
                win.selection,
                planned_scene_nb,
                total_px,
            );
            let held = cogzilla_kernel::pixel_selection::Fold::<f64>::held_bytes(
                win.selection,
                scene_i + 1,
                planned_scene_nb,
                total_px,
            );
            let scene = planned_scene_nb.saturating_mul(total_px).saturating_mul(8);
            lease.try_grow_to(
                retained.saturating_add(fold.saturating_add(held).saturating_add(scene) as u64),
            )?;

            let mut scene_bytes: Vec<u8> = Vec::new();
            let mut scene_integer = true;
            for (spec, cog) in p.assets.iter().zip(&cogs) {
                let db = cog.index.full_res().samples_per_pixel;
                let st = cog.index.full_res().sample_type;
                let bands_sel: Vec<u16> = if let Some(ref idx) = spec.indexes {
                    idx.clone()
                } else if !p.bidx.is_empty() {
                    p.bidx.to_vec()
                } else {
                    (1..=db.max(1)).collect()
                };
                for &b in &bands_sel {
                    if b == 0 || b > db {
                        return Err(TilerError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {db} bands)"
                        )));
                    }
                }
                let mut band_req = RenderStyle::MultiBand { bands_1based: bands_sel.clone() };
                let single = [cog.clone()];
                if p.unscale {
                    apply_unscale(&mut band_req, &single);
                }
                scene_integer &= reads_whole(&band_req, st);
                let default_ortho = OrthoOptions::default();
                let raw = match render_crs_bbox_with_ortho(
                    tiler,
                    &single,
                    &crate::bbox::BboxRenderRequest {
                        bbox: p.bbox,
                        dst_crs: p.dst_crs,
                        native_preview: false,
                        width: out_w,
                        height: out_h,
                        poly_mask: p.poly_mask,
                        style: &band_req,
                        resample,
                        format: OutputFormat::RawF64,
                        nodata_override: p.nodata,
                        custom_lut: None,
                        color_formula: None,
                        return_mask: true,
                        unscale: p.unscale,
                        ortho: &default_ortho,
                    },
                )
                .await
                {
                    Ok(b) => b,
                    Err(TilerError::NotFound(_)) => continue 'scene,
                    Err(e) => return Err(e),
                };
                if raw.len() != bands_sel.len() * total_px * 8 {
                    continue 'scene;
                }
                scene_bytes.extend_from_slice(&raw);
            }
            let absent = crate::mosaic::fold::scene_absent_f64(p.nodata, &cogs[cogs.len() - 1]);
            if acc.push(&scene_bytes, absent, scene_integer)?.record(&mut used_assets, w_idx, item_label) {
                break;
            }
        }
        let selected = acc.finish();
        retained += selected.as_ref().map_or(0, |s| s.values.len() as u64 * 8);
        lease.shrink_to(retained);
        per_window.push(selected);
    }

    if per_window.iter().any(Option::is_some) {
        let outputs = crate::stac::server_helpers::expression_parts(p.expr_raw)
            .count()
            .max(1);
        let output_bytes = cogzilla_raster::checked_working_bytes(&[outputs, total_px, 4])
            .and_then(|bytes| retained.checked_add(bytes))
            .ok_or_else(|| tiler.working_mem.reject_too_large(u64::MAX))?;
        lease.try_grow_to(output_bytes)?;
    }
    let (selected, orig_parts) = eval_temporal_window_planes(
        per_window,
        total_px,
        p.expr_raw,
        Some(p.asset_names),
        || TilerError::NoContent,
    )?;
    Ok((selected, used_assets, orig_parts))
}

/// Point-composited temporal window result: `(values, band_names, orig_parts, used_assets)`.
pub type CompositeWindowsPointResult = (Vec<Value>, Vec<String>, Vec<String>, Vec<String>);

/// Composite each temporal window at `(lon, lat)` and evaluate `expr_raw` across epochs.
#[allow(clippy::too_many_arguments)]
pub async fn composite_windows_point<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    assets: &[AssetSpec],
    asset_names: &[String],
    asset_as_band: bool,
    expr_raw: &str,
    quality_expr: Option<&str>,
    nodata: Option<f64>,
    unscale: bool,
    lon: f64,
    lat: f64,
    mode: EpochFootprintMode,
    max_scenes_per_tile: usize,
) -> Result<CompositeWindowsPointResult, TilerError> {
    crate::mosaic::bitemporal::validate_window_quality_expr(
        windows.iter().map(|w| w.selection),
        quality_expr,
    )?;
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::NoContent);
    };
    let ortho = OrthoOptions::default();
    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();

    for (w_idx, win) in windows.iter().enumerate() {
        let mut acc = PointWindowAcc::new(win.selection, quality_expr);
        'scene: for (item_label, hrefs) in win.scenes.iter().take(max_scenes_per_tile) {
            if assets.is_empty() || hrefs.len() != assets.len() {
                continue;
            }
            let mut scene_vals = Vec::new();
            let mut integer = !unscale;
            let mut absent = 0.0;
            for (spec, href) in assets.iter().zip(hrefs) {
                let cog = match tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata)) {
                    Ok(c) => c,
                    Err(err) if err.is_fatal() => return Err(err),
                    Err(_) => continue 'scene,
                };
                integer &= cog.index.full_res().sample_type.storable_range().is_some();
                absent = crate::mosaic::fold::scene_absent_f64(nodata, &cog);
                let sampled = match sample_cog_points_at_ifd_with_ortho(
                    tiler,
                    &cog,
                    &[(norm_lon, lat)],
                    &CogPointSampleOptions {
                        ifd_idx: 0,
                        selected_bands_1based: None,
                        resample: ResampleMode::Nearest,
                        unscale,
                        nodata_override: nodata,
                        max_blocks: 0,
                        ortho: &ortho,
                    },
                )
                .await
                {
                    Ok(s) if s.blocks_fetched > 0 => s,
                    Ok(_) | Err(TilerError::NotFound(_)) => continue 'scene,
                    Err(e) => return Err(e),
                };
                let bands: Vec<f64> = sampled
                    .values_as_json_rows()
                    .into_iter()
                    .next()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect();
                let (aplan, _) = asset_bands(spec, bands.len(), asset_as_band)?;
                aplan.pixel(&bands, &mut scene_vals);
            }
            if acc.push(&scene_vals, integer, absent)?.record(&mut used_assets, w_idx, item_label) {
                break;
            }
        }
        per_win_vals.push(acc.finish());
    }

    let (out_vals, names, descs) =
        eval_temporal_window_point(per_win_vals, expr_raw, Some(asset_names), mode)?;
    Ok((out_vals, names, descs, used_assets))
}

pub use crate::encode::encode_raw_f32_or_npy;
pub use crate::mosaic::bitemporal::compute_temporal_feature_stats;

/// Build the per-window cache signature for temporal mosaic tiles.
pub fn temporal_window_cache_sig(entries: &[(String, String, Vec<String>)]) -> String {
    entries
        .iter()
        .enumerate()
        .map(|(i, (dt_key, sel_name, ids))| {
            format!("t{}:dt={dt_key}:ps={sel_name}:items=[{}]", i + 1, ids.join(","))
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Resolve output dimensions for a temporal bbox/feature composite from the first COG's resolution
/// (falling back to `fallback_dims` when no COG can be opened).
pub async fn resolve_temporal_part_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    first_cog: Option<&str>,
    size: super::warp_math::PartSize,
    out_bbox: [f64; 4],
    dst_crs: &CrsModel,
    fallback_dims: impl FnOnce() -> (u32, u32),
) -> (u32, u32) {
    if let Some(u) = first_cog
        && let Ok(cog) = tiler.open_cog(u).await
    {
        let crs = tiler.get_or_build_crs(&cog).unwrap_or(CrsModel::Geographic);
        let res = super::warp_math::warped_resolution_crs(&crs, &cog, dst_crs).unwrap_or(1.0);
        let (w, h) = super::warp_math::part_dims(size, out_bbox, res);
        return (w.clamp(1, 4096) as u32, h.clamp(1, 4096) as u32);
    }
    fallback_dims()
}

/// Resolved tile geometry, buffered bbox, and destination CRS for a temporal tile request.
#[derive(Debug)]
pub struct TemporalTileGeom {
    pub z: u8,
    pub x: u32,
    pub y: u32,
    pub geom: Value,
    pub buf_bbox: [f64; 4],
    pub dst_crs: CrsModel,
}

/// Resolve tile geometry, buffered bounds, and CRS for either `WebMercatorQuad` or any other TMS.
/// Returns `Ok(None)` when the tile is out of bounds (HTTP 204).
pub fn resolve_temporal_tile_geom(
    tms_def: &'static cogzilla_tms::TmsDef,
    zs: &str,
    xs: &str,
    y: u32,
    buffer: f32,
    side: u32,
    buffered_3857: impl FnOnce(u8, u32, u32, f32, u32) -> [f64; 4],
) -> Result<Option<TemporalTileGeom>, Result<&'static str, TilerError>> {
    if tms_def.id == "WebMercatorQuad" {
        let z = zs.parse::<u32>().map_err(|_| Ok("z"))?;
        let x = xs.parse::<u32>().map_err(|_| Ok("x"))?;
        if z > 30 || (x as u64) >= (1u64 << z) || (y as u64) >= (1u64 << z) {
            return Ok(None);
        }
        let coord = cogzilla_proj::TileCoord { z: z as u8, x, y };
        let buf_bbox = if buffer > 0.0 {
            buffered_3857(coord.z, coord.x, coord.y, buffer, side)
        } else {
            let (w, s, e, n) = cogzilla_proj::tile_bounds_3857(coord);
            [w, s, e, n]
        };
        Ok(Some(TemporalTileGeom {
            z: coord.z,
            x: coord.x,
            y: coord.y,
            geom: super::tms_ops::tile_polygon_wgs84(coord),
            buf_bbox,
            dst_crs: CrsModel::Epsg3857,
        }))
    } else {
        let Some((matrix, x, y)) = super::tms_ops::parse_tms_tile_addr(tms_def, zs, xs, y).map_err(Ok)? else {
            return Ok(None);
        };
        let Some(geom) = super::tms_ops::tms_tile_polygon_wgs84(tms_def, matrix, x, y) else {
            return Ok(None);
        };
        let Some(buf_bbox) = tms_def.tile_bounds_for_matrix(matrix, x, y, buffer, side) else {
            return Ok(None);
        };
        let dst_crs = tms_def.crs_model().map_err(|e| Err(TilerError::from(e)))?;
        Ok(Some(TemporalTileGeom { z: 0, x, y, geom, buf_bbox, dst_crs }))
    }
}

#[cfg(test)]
mod tests;
