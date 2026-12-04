//! Multi-window temporal mosaic compositing (raster & point) for pgSTAC routes.

use std::sync::Arc;

use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::point_expr::Program;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::bbox::render_crs_bbox_with_ortho;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
use crate::stac::{EpochFootprintMode, rewrite_temporal_window_expr};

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

/// Split semicolon-separated expression parts, ignoring empty trailing parts.
fn split_expr_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|s| !s.is_empty())
}

/// Composite each temporal window over `bbox` in `dst_crs` and evaluate `expr_raw` across epochs.
pub async fn composite_windows_raster<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    p: &TemporalRasterParams<'_>,
    apply_unscale: impl Fn(&mut BandRequest, &[Arc<OpenedCog>]),
    reads_whole: impl Fn(&BandRequest, SampleType) -> bool,
) -> Result<(Selected, Vec<String>, Vec<String>), TilerError> {
    crate::mosaic::bitemporal::validate_window_quality_expr(
        windows.iter().map(|w| w.selection),
        p.quality_expr,
    )?;
    let out_w = p.out_w.clamp(1, 4096);
    let out_h = p.out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);
    let max_held_per_win = MAX_HELD_BYTES / n_epochs;
    let max_work_per_win = MAX_WORKING_BYTES / n_epochs;

    let mut per_window: Vec<Option<Selected>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut ref_bands = None;

    for (w_idx, win) in windows.iter().enumerate() {
        if win.scenes.is_empty() {
            per_window.push(None);
            continue;
        }
        let method = win.selection;
        let mut fold: Option<Fold> = None;
        let mut taken = 0usize;
        let mut any_ok = false;

        for (scene_i, (item_label, hrefs)) in win.scenes.iter().take(p.max_scenes_per_tile).enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let mut cogs = Vec::with_capacity(hrefs.len());
            for h in hrefs {
                cogs.push(tiler.open_cog(h).await.map(|c| tiler.store.with_nodata(&c, p.nodata))?);
            }
            let same_crs = cogs[0].index.geo_keys.projected_cs_type == Some(p.dst_epsg)
                || (p.dst_epsg == 4326 && cogs[0].index.geo_keys.projected_cs_type.is_none());
            let resample = if same_crs { p.resampling } else { p.reproject };

            // Preflight planned scene band count against per-window working/held budgets BEFORE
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
            if planned_scene_nb > 0
                && fold.is_none()
                && Fold::<f32>::working_bytes(method, planned_scene_nb, total_px) > max_work_per_win
            {
                return Err(TilerError::BadRequest(
                    "temporal window image exceeds pixel_selection working memory limit".into(),
                ));
            }

            let mut scene_bytes: Vec<u8> = Vec::new();
            let mut scene_nb = 0usize;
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
                let mut band_req = BandRequest::MultiBand { bands_1based: bands_sel.clone() };
                let single = [cog.clone()];
                if p.unscale {
                    apply_unscale(&mut band_req, &single);
                }
                scene_integer &= reads_whole(&band_req, st);
                let default_ortho = OrthoOptions::default();
                let raw = match render_crs_bbox_with_ortho(
                    tiler,
                    &single,
                    &crate::bbox::BboxBandRenderRequest {
                        bbox: p.bbox,
                        dst_crs: p.dst_crs,
                        native_preview: false,
                        width: out_w,
                        height: out_h,
                        poly_mask: p.poly_mask,
                        bands: &band_req,
                        resample,
                        format: OutputFormat::RawF32,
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
                    Err(TilerError::NotFound(_)) => {
                        scene_nb = 0;
                        break;
                    }
                    Err(e) => return Err(e),
                };
                if total_px > 0 && raw.len() == bands_sel.len() * total_px * 4 {
                    scene_nb += bands_sel.len();
                    scene_bytes.extend_from_slice(&raw);
                }
            }
            if scene_nb == 0 || scene_bytes.len() != scene_nb * total_px * 4 {
                continue;
            }
            any_ok = true;
            let fold_ref = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && scene_nb < 2 {
                        return Err(TilerError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    if Fold::<f32>::working_bytes(method, scene_nb, total_px) > max_work_per_win {
                        return Err(TilerError::BadRequest(
                            "temporal window image exceeds pixel_selection working memory limit".into(),
                        ));
                    }
                    let absent = p.nodata.map(|v| v as f32).or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::try_new(
                            method,
                            scene_nb,
                            total_px,
                            method.accepts_quality_expr().then_some(p.quality_expr).flatten(),
                        )
                        .map_err(|e| TilerError::BadRequest(e.to_string()))?
                        .absent_as(absent),
                    )
                }
            };
            if fold_ref.bands() != scene_nb {
                continue;
            }
            taken += 1;
            if Fold::<f32>::held_bytes(method, taken, scene_nb, total_px) > max_held_per_win {
                return Err(TilerError::BadRequest(format!(
                    "{taken} items exceed temporal window pixel_selection={} memory limit",
                    method.name()
                )));
            }
            fold_ref.add_le_bytes(&scene_bytes, scene_integer);
            used_assets.push(format!("t{}:{item_label}", w_idx + 1));
            if fold_ref.is_done() {
                break;
            }
        }
        if !any_ok {
            per_window.push(None);
            continue;
        }
        let finished = fold.and_then(Fold::finish);
        if let Some(ref sel) = finished {
            ref_bands.get_or_insert(sel.bands);
        }
        per_window.push(finished);
    }

    if per_window.iter().all(Option::is_none) {
        return Err(TilerError::NoContent);
    }
    let fallback_nb = ref_bands.unwrap_or_else(|| p.asset_names.len().max(1)).max(1);
    let mut window_bands = Vec::with_capacity(n_epochs);
    let mut stacked = Vec::new();
    for sel_opt in per_window {
        match sel_opt {
            Some(sel) => {
                window_bands.push(sel.bands);
                stacked.extend_from_slice(&sel.values);
            }
            None => {
                window_bands.push(fallback_nb);
                stacked.resize(stacked.len() + fallback_nb * total_px, f32::NAN);
            }
        }
    }
    let (rewritten, _, _) = rewrite_temporal_window_expr(p.expr_raw, &window_bands, Some(p.asset_names))?;
    let orig_parts: Vec<String> = split_expr_parts(p.expr_raw).map(str::to_string).collect();
    let mut progs = Vec::new();
    for part in split_expr_parts(&rewritten) {
        progs.push(ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            TilerError::BadRequest(format!("invalid temporal expression '{part}': {e}"))
        })?);
    }
    let out_bands = progs.len().max(1);
    let mut out_vals = vec![f32::NAN; out_bands * total_px];
    let max_used = progs.iter().map(|p| p.used_bands.len()).max().unwrap_or(1).max(1);
    let mut slot_vals = vec![f32::NAN; max_used];
    for px in 0..total_px {
        for (bi, prog) in progs.iter().enumerate() {
            for (si, &band_1) in prog.used_bands.iter().enumerate() {
                slot_vals[si] = stacked[(band_1 as usize - 1) * total_px + px];
            }
            out_vals[bi * total_px + px] = prog.eval(&slot_vals[..prog.used_bands.len()]);
        }
    }
    Ok((Selected { bands: out_bands, values: out_vals }, used_assets, orig_parts))
}

/// Point-composited temporal window result: `(values, band_names, used_assets, orig_parts)`.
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
    let mut ref_nb = None;

    for (w_idx, win) in windows.iter().enumerate() {
        if win.scenes.is_empty() {
            per_win_vals.push(None);
            continue;
        }
        let mut fold: Option<Fold<f64>> = None;
        let mut raw_nb_opt: Option<usize> = None;
        let mut any_hit = false;
        for (item_label, hrefs) in win.scenes.iter().take(max_scenes_per_tile) {
            let mut scene_vals = Vec::new();
            let mut missed = false;
            for (spec, href) in assets.iter().zip(hrefs) {
                let cog = match tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata)) {
                    Ok(c) => c,
                    Err(_) => {
                        missed = true;
                        break;
                    }
                };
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
                    Ok(_) | Err(TilerError::NotFound(_)) => {
                        missed = true;
                        break;
                    }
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
            if missed || scene_vals.is_empty() {
                continue;
            }
            let nb = scene_vals.len();
            let f = match &mut fold {
                Some(f) => f,
                None => {
                    if win.selection.by_last_band() && nb < 2 {
                        return Err(TilerError::BadRequest(
                            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
                        ));
                    }
                    raw_nb_opt = Some(nb);
                    let win_qe = quality_expr.filter(|_| win.selection.accepts_quality_expr());
                    let mut nf = Fold::<f64>::try_new(win.selection, nb, 1, win_qe)
                        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
                    if let Some(nd) = nodata {
                        nf = nf.absent_as(nd);
                    }
                    fold.insert(nf)
                }
            };
            if raw_nb_opt == Some(nb) {
                any_hit = true;
                used_assets.push(format!("t{}:{item_label}", w_idx + 1));
                f.add(scene_vals.into_iter(), false);
                if f.is_done() {
                    break;
                }
            }
        }
        if !any_hit {
            per_win_vals.push(None);
            continue;
        }
        let vals = match fold.and_then(Fold::finish) {
            Some(s) => s.values,
            None => vec![f64::NAN; raw_nb_opt.unwrap_or(1)],
        };
        ref_nb.get_or_insert(vals.len());
        per_win_vals.push(Some(vals));
    }

    if per_win_vals.iter().all(Option::is_none) {
        return Err(TilerError::NoContent);
    }
    let fallback = ref_nb.unwrap_or(asset_names.len().max(1)).max(1);
    let mut window_bands = Vec::with_capacity(windows.len());
    let mut row = Vec::new();
    for vo in per_win_vals {
        match vo {
            Some(v) => {
                window_bands.push(v.len());
                row.extend(v);
            }
            None => {
                window_bands.push(fallback);
                row.resize(row.len() + fallback, f64::NAN);
            }
        }
    }
    let (rewritten, _, _) = rewrite_temporal_window_expr(expr_raw, &window_bands, Some(asset_names))?;
    let prog = Program::parse(&rewritten, row.len()).map_err(TilerError::BadRequest)?;
    let n_parts = prog.len();
    let descs: Vec<String> = split_expr_parts(expr_raw).map(str::to_string).collect();
    let mut out_vals = Vec::with_capacity(n_parts);
    let mut names = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        let v = prog.eval(p, &row);
        out_vals.push(if v.is_finite() { json!(v) } else { Value::Null });
        names.push(format!("b{}", p + 1));
    }
    if out_vals.iter().all(Value::is_null) && mode == EpochFootprintMode::Intersection {
        return Err(TilerError::NoContent);
    }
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
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
    };
    use cogzilla_tms::TmsDef;

    use crate::pgstac_ops::warp_math::PartSize;

    #[allow(clippy::too_many_arguments)]
    fn make_cog(
        bands: usize,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        kind: SampleType,
        nodata: Option<f64>,
        pixel_fn: impl Fn(usize, u32, u32) -> f64,
    ) -> Vec<u8> {
        let mut values = Vec::with_capacity(bands * (w as usize) * (h as usize));
        for b in 0..bands {
            for y in 0..h {
                for x in 0..w {
                    values.push(pixel_fn(b, x, y));
                }
            }
        }
        write_geotiff_typed_f64_with_nodata_and_options(
            &values,
            bands,
            kind,
            nodata,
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

    fn noop_unscale(_req: &mut BandRequest, _cogs: &[Arc<OpenedCog>]) {}

    fn whole_integer(_req: &BandRequest, st: SampleType) -> bool {
        !matches!(st, SampleType::Float16 | SampleType::Float32 | SampleType::Float64)
    }

    #[test]
    fn split_expr_parts_trims_and_skips_empty() {
        let parts: Vec<&str> = split_expr_parts(" t2_b1 - t1_b1 ; ; t1_b1 + t2_b1 ; ").collect();
        assert_eq!(parts, vec!["t2_b1 - t1_b1", "t1_b1 + t2_b1"]);
        assert_eq!(split_expr_parts(" ; ; ").count(), 0);
    }

    #[test]
    fn temporal_window_cache_sig_formats_windows_deterministically() {
        assert_eq!(temporal_window_cache_sig(&[]), "");
        let entries = vec![
            (
                "2023-01-01/2023-01-31".into(),
                "first".into(),
                vec!["item-a".into(), "item-b".into()],
            ),
            ("2024-01-01/2024-01-31".into(), "mean".into(), vec![]),
        ];
        assert_eq!(
            temporal_window_cache_sig(&entries),
            "t1:dt=2023-01-01/2023-01-31:ps=first:items=[item-a,item-b];t2:dt=2024-01-01/2024-01-31:ps=mean:items=[]"
        );
    }

    #[test]
    fn resolve_temporal_tile_geom_web_mercator_validation_and_buffer() {
        let wm = TmsDef::by_id("WebMercatorQuad").expect("WebMercatorQuad");

        // Invalid z / x strings
        assert!(matches!(
            resolve_temporal_tile_geom(wm, "bad", "0", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
            Err(Ok("z"))
        ));
        assert!(matches!(
            resolve_temporal_tile_geom(wm, "1", "bad", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
            Err(Ok("x"))
        ));

        // Out-of-bounds z, x, y return Ok(None)
        assert!(
            resolve_temporal_tile_geom(wm, "31", "0", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4])
                .unwrap()
                .is_none()
        );
        assert!(
            resolve_temporal_tile_geom(wm, "2", "4", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4])
                .unwrap()
                .is_none()
        );
        assert!(
            resolve_temporal_tile_geom(wm, "2", "0", 4, 0.0, 256, |_, _, _, _, _| [0.0; 4])
                .unwrap()
                .is_none()
        );

        // Unbuffered tile does not call buffered_3857 and returns exact tile_bounds_3857
        let called = AtomicBool::new(false);
        let geom = resolve_temporal_tile_geom(wm, "2", "1", 1, 0.0, 256, |_, _, _, _, _| {
            called.store(true, Ordering::SeqCst);
            [1.0, 2.0, 3.0, 4.0]
        })
        .unwrap()
        .expect("valid tile");
        assert!(!called.load(Ordering::SeqCst));
        assert_eq!((geom.z, geom.x, geom.y), (2, 1, 1));
        assert!(matches!(geom.dst_crs, CrsModel::Epsg3857));
        let (w, s, e, n) = cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord { z: 2, x: 1, y: 1 });
        assert_eq!(geom.buf_bbox, [w, s, e, n]);
        assert_eq!(geom.geom["type"], "Polygon");

        // Buffered tile invokes buffered_3857 callback
        let buffered = resolve_temporal_tile_geom(wm, "2", "1", 1, 2.0, 256, |z, x, y, b, side| {
            assert_eq!((z, x, y, side), (2, 1, 1, 256));
            assert!((b - 2.0).abs() < 1e-6);
            [-10.0, -20.0, 30.0, 40.0]
        })
        .unwrap()
        .expect("valid buffered tile");
        assert_eq!(buffered.buf_bbox, [-10.0, -20.0, 30.0, 40.0]);
    }

    #[test]
    fn resolve_temporal_tile_geom_non_web_mercator_tms() {
        let wgs84 = TmsDef::by_id("WorldCRS84Quad").expect("WorldCRS84Quad");

        // Valid tile at zoom 0, x=0, y=0
        let geom = resolve_temporal_tile_geom(wgs84, "0", "0", 0, 0.0, 256, |_, _, _, _, _| {
            panic!("buffered_3857 must not be called for non-WebMercator TMS")
        })
        .unwrap()
        .expect("valid WorldCRS84Quad tile");
        assert_eq!((geom.z, geom.x, geom.y), (0, 0, 0));
        assert!(matches!(geom.dst_crs, CrsModel::Geographic));
        assert_eq!(geom.geom["type"], "Polygon");
        assert!(geom.buf_bbox[2] > geom.buf_bbox[0]);
        assert!(geom.buf_bbox[3] > geom.buf_bbox[1]);

        // Out-of-bounds y returns Ok(None)
        assert!(
            resolve_temporal_tile_geom(wgs84, "0", "0", 99, 0.0, 256, |_, _, _, _, _| [0.0; 4])
                .unwrap()
                .is_none()
        );

        // Invalid x returns Err(Ok("x"))
        assert!(matches!(
            resolve_temporal_tile_geom(wgs84, "0", "nope", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
            Err(Ok("x"))
        ));
    }

    #[tokio::test]
    async fn resolve_temporal_part_dims_uses_cog_or_fallback() {
        let store = MemoryByteStore::new();
        let uri = "mem://bitemp_part_dims_wgs84.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(
            uri,
            make_cog(1, 32, 16, bbox, 4326, SampleType::Uint8, None, |_, _, _| 42.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // None first_cog -> fallback
        let dims_none = resolve_temporal_part_dims(
            &tiler,
            None,
            PartSize::Query { max_size: Some(64), width: None, height: None },
            bbox,
            &CrsModel::Geographic,
            || (12, 34),
        )
        .await;
        assert_eq!(dims_none, (12, 34));

        // Unopenable first_cog -> fallback
        let dims_missing = resolve_temporal_part_dims(
            &tiler,
            Some("mem://bitemp_part_dims_missing.tif"),
            PartSize::Query { max_size: Some(64), width: None, height: None },
            bbox,
            &CrsModel::Geographic,
            || (56, 78),
        )
        .await;
        assert_eq!(dims_missing, (56, 78));

        // Valid COG with explicit width/height capped at 4096
        let dims_explicit = resolve_temporal_part_dims(
            &tiler,
            Some(uri),
            PartSize::Query { max_size: None, width: Some(5000), height: Some(20) },
            bbox,
            &CrsModel::Geographic,
            || (1, 1),
        )
        .await;
        assert_eq!(dims_explicit, (4096, 20));

        // Valid COG with max_size derives aspect-preserving dims from COG resolution
        let dims_max = resolve_temporal_part_dims(
            &tiler,
            Some(uri),
            PartSize::Query { max_size: Some(16), width: None, height: None },
            bbox,
            &CrsModel::Geographic,
            || (99, 99),
        )
        .await;
        assert!(dims_max.0 >= 1 && dims_max.0 <= 16);
        assert!(dims_max.1 >= 1 && dims_max.1 <= 16);
    }

    #[tokio::test]
    async fn composite_windows_raster_validation_and_empty_errors() {
        let store = MemoryByteStore::new();
        let uri_1b = "mem://bitemp_raster_val_1b.tif";
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(
            uri_1b,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 10.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let assets = [AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let asset_names = vec!["data".to_string()];

        // quality_expr rejected when no window uses quality_high/quality_low
        let windows_first = [TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![("s1".into(), vec![uri_1b.into()])],
        }];
        let err = composite_windows_raster(
            &tiler,
            &windows_first,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[],
                expr_raw: "t1_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: Some("b1"),
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect_err("quality_expr with Selection::First must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // All windows empty -> NoContent
        let windows_empty = [
            TemporalWindowScenes { selection: Selection::First, scenes: vec![] },
            TemporalWindowScenes { selection: Selection::First, scenes: vec![] },
        ];
        let err = composite_windows_raster(
            &tiler,
            &windows_empty,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[],
                expr_raw: "t2_b1 - t1_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: None,
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect_err("empty windows must return NoContent");
        assert!(matches!(err, TilerError::NoContent));

        // Out-of-range bidx -> BadRequest
        let err = composite_windows_raster(
            &tiler,
            &windows_first,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[2],
                expr_raw: "t1_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: None,
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect_err("out-of-range bidx must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // LastBandHigh with single-band scene -> BadRequest
        let windows_last = [TemporalWindowScenes {
            selection: Selection::LastBandHigh,
            scenes: vec![("s1".into(), vec![uri_1b.into()])],
        }];
        let err = composite_windows_raster(
            &tiler,
            &windows_last,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[],
                expr_raw: "t1_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: None,
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect_err("lastbandhigh with 1 band must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn composite_windows_raster_multi_epoch_selection_and_missing_window() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_t1_a = "mem://bitemp_raster_t1_a.tif";
        let uri_t1_b = "mem://bitemp_raster_t1_b.tif";
        let uri_t2 = "mem://bitemp_raster_t2.tif";
        store.insert(
            uri_t1_a,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 10.0),
        );
        store.insert(
            uri_t1_b,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 30.0),
        );
        store.insert(
            uri_t2,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 50.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let assets = [AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let asset_names = vec!["data".to_string()];

        // Window 1 uses Mean across 2 scenes (avg = 20.0); Window 2 uses First (50.0) and short-circuits
        let windows = [
            TemporalWindowScenes {
                selection: Selection::Mean,
                scenes: vec![
                    ("a".into(), vec![uri_t1_a.into()]),
                    ("b".into(), vec![uri_t1_b.into()]),
                ],
            },
            TemporalWindowScenes {
                selection: Selection::First,
                scenes: vec![
                    ("c".into(), vec![uri_t2.into()]),
                    ("d_unused".into(), vec![uri_t1_a.into()]),
                ],
            },
        ];
        let (selected, used, orig_parts) = composite_windows_raster(
            &tiler,
            &windows,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[],
                expr_raw: "t2_b1 - t1_b1; t1_b1 + t2_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: None,
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect("multi-epoch composite");

        assert_eq!(selected.bands, 2);
        assert_eq!(selected.values.len(), 2 * 16);
        assert!(selected.values[..16].iter().all(|&v| (v - 30.0).abs() < 1e-3));
        assert!(selected.values[16..].iter().all(|&v| (v - 70.0).abs() < 1e-3));
        // Selection::First on window 2 stopped after "c"
        assert_eq!(used, vec!["t1:a", "t1:b", "t2:c"]);
        assert_eq!(orig_parts, vec!["t2_b1 - t1_b1", "t1_b1 + t2_b1"]);

        // Missing second window fills t2 with NaN while preserving t1
        let windows_partial = [
            TemporalWindowScenes {
                selection: Selection::First,
                scenes: vec![("a".into(), vec![uri_t1_a.into()])],
            },
            TemporalWindowScenes { selection: Selection::First, scenes: vec![] },
        ];
        let (partial, used_partial, _) = composite_windows_raster(
            &tiler,
            &windows_partial,
            &TemporalRasterParams {
                assets: &assets,
                asset_names: &asset_names,
                bidx: &[],
                expr_raw: "t1_b1; t2_b1",
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                quality_expr: None,
                nodata: None,
                unscale: false,
                bbox,
                dst_crs: &CrsModel::Geographic,
                dst_epsg: 4326,
                out_w: 2,
                out_h: 2,
                poly_mask: None,
                max_scenes_per_tile: 10,
            },
            noop_unscale,
            whole_integer,
        )
        .await
        .expect("partial window composite");
        assert_eq!(partial.bands, 2);
        assert!(partial.values[..4].iter().all(|&v| (v - 10.0).abs() < 1e-3));
        assert!(partial.values[4..].iter().all(|v| v.is_nan()));
        assert_eq!(used_partial, vec!["t1:a"]);

        // Mixed [Uint8(2), Float32(3.0)] Mean must downgrade integer mode to float in BOTH orders.
        let store_mixed = MemoryByteStore::new();
        let uri_int = "mem://bitemp_int2.tif";
        let uri_flt = "mem://bitemp_flt3.tif";
        store_mixed.insert(
            uri_int,
            make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 2.0),
        );
        store_mixed.insert(
            uri_flt,
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 3.0),
        );
        let tiler_mixed = TilerContext::new(store_mixed, 4 * 1024 * 1024);
        for scenes in [
            vec![
                ("int".into(), vec![uri_int.into()]),
                ("flt".into(), vec![uri_flt.into()]),
            ],
            vec![
                ("flt".into(), vec![uri_flt.into()]),
                ("int".into(), vec![uri_int.into()]),
            ],
        ] {
            let win = [TemporalWindowScenes {
                selection: Selection::Mean,
                scenes,
            }];
            let (sel, _, _) = composite_windows_raster(
                &tiler_mixed,
                &win,
                &TemporalRasterParams {
                    assets: &assets,
                    asset_names: &asset_names,
                    bidx: &[],
                    expr_raw: "t1_b1",
                    resampling: ResampleMode::Nearest,
                    reproject: ResampleMode::Nearest,
                    quality_expr: None,
                    nodata: None,
                    unscale: false,
                    bbox,
                    dst_crs: &CrsModel::Geographic,
                    dst_epsg: 4326,
                    out_w: 2,
                    out_h: 2,
                    poly_mask: None,
                    max_scenes_per_tile: 10,
                },
                noop_unscale,
                whole_integer,
            )
            .await
            .expect("mixed int/float mean");
            assert!(
                sel.values.iter().all(|&v| (v - 2.5).abs() < 1e-5),
                "mixed [int 2, float 3.0] mean must equal 2.5 regardless of order, got {:?}",
                sel.values
            );
        }
    }

    #[tokio::test]
    async fn composite_windows_point_evaluates_epochs_modes_and_errors() {
        let store = MemoryByteStore::new();
        let bbox = [10.0, 20.0, 12.0, 22.0];
        let uri_t1_a = "mem://bitemp_pt_t1_a.tif";
        let uri_t1_b = "mem://bitemp_pt_t1_b.tif";
        let uri_t2 = "mem://bitemp_pt_t2.tif";
        store.insert(
            uri_t1_a,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 10.0),
        );
        store.insert(
            uri_t1_b,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 20.0),
        );
        store.insert(
            uri_t2,
            make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 45.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let assets = [AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let asset_names = vec!["data".to_string()];

        // Non-finite longitude -> NoContent
        let windows = [
            TemporalWindowScenes {
                selection: Selection::Mean,
                scenes: vec![
                    ("a".into(), vec![uri_t1_a.into()]),
                    ("b".into(), vec![uri_t1_b.into()]),
                ],
            },
            TemporalWindowScenes {
                selection: Selection::First,
                scenes: vec![("c".into(), vec![uri_t2.into()])],
            },
        ];
        let err = composite_windows_point(
            &tiler,
            &windows,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1",
            None,
            None,
            false,
            f64::NAN,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect_err("NaN lon must return NoContent");
        assert!(matches!(err, TilerError::NoContent));

        // Point outside COG bounds -> NoContent
        let err = composite_windows_point(
            &tiler,
            &windows,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1",
            None,
            None,
            false,
            -50.0,
            -50.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect_err("out-of-bounds point must return NoContent");
        assert!(matches!(err, TilerError::NoContent));

        // Point inside COG bounds evaluates Mean on t1 (15.0) and First on t2 (45.0)
        let (vals, names, descs, used) = composite_windows_point(
            &tiler,
            &windows,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1; t2_b1 / t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect("point composite");
        assert_eq!(names, vec!["b1", "b2"]);
        assert_eq!(descs, vec!["t2_b1 - t1_b1", "t2_b1 / t1_b1"]);
        assert_eq!(used, vec!["t1:a", "t1:b", "t2:c"]);
        assert!((vals[0].as_f64().unwrap() - 30.0).abs() < 1e-6);
        assert!((vals[1].as_f64().unwrap() - 3.0).abs() < 1e-6);

        // Missing second window with t2_b1 - t1_b1 -> all null:
        // Intersection returns NoContent, Union returns [null]
        let windows_one = [
            TemporalWindowScenes {
                selection: Selection::First,
                scenes: vec![("a".into(), vec![uri_t1_a.into()])],
            },
            TemporalWindowScenes { selection: Selection::First, scenes: vec![] },
        ];
        let err_inter = composite_windows_point(
            &tiler,
            &windows_one,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Intersection,
            10,
        )
        .await
        .expect_err("Intersection with all-null result must return NoContent");
        assert!(matches!(err_inter, TilerError::NoContent));

        let (vals_union, _, _, _) = composite_windows_point(
            &tiler,
            &windows_one,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect("Union with null result returns Ok");
        assert_eq!(vals_union, vec![Value::Null]);

        // LastBandHigh with 1-band asset -> BadRequest
        let windows_last = [TemporalWindowScenes {
            selection: Selection::LastBandHigh,
            scenes: vec![("a".into(), vec![uri_t1_a.into()])],
        }];
        let err_last = composite_windows_point(
            &tiler,
            &windows_last,
            &assets,
            &asset_names,
            false,
            "t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect_err("lastbandhigh with 1 band must fail");
        assert!(matches!(err_last, TilerError::BadRequest(_)));

        // Empty quality_high window with quality_expr: None -> BadRequest (before NoContent).
        let windows_empty_q = [
            TemporalWindowScenes { selection: Selection::QualityHigh, scenes: vec![] },
            TemporalWindowScenes { selection: Selection::First, scenes: vec![] },
        ];
        let err_q_pt = composite_windows_point(
            &tiler,
            &windows_empty_q,
            &assets,
            &asset_names,
            false,
            "t2_b1 - t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
        .expect_err("empty quality_high window without quality_expr must fail upfront");
        assert!(matches!(err_q_pt, TilerError::BadRequest(_)));

        let crs_4326 = CrsModel::from_epsg(4326).unwrap();
        let raster_params = TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[],
            expr_raw: "t2_b1 - t1_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: None,
            nodata: None,
            unscale: false,
            bbox: [10.0, 20.0, 12.0, 22.0],
            dst_crs: &crs_4326,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            max_scenes_per_tile: 10,
        };
        let err_q_ras = composite_windows_raster(
            &tiler,
            &windows_empty_q,
            &raster_params,
            |_, _| {},
            |_, _| false,
        )
        .await
        .expect_err("empty quality_high window without quality_expr must fail upfront in raster");
        assert!(matches!(err_q_ras, TilerError::BadRequest(_)));
    }
}
