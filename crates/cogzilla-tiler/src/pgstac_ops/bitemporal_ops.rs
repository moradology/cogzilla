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
use crate::point_batch::sample_cog_points_at_ifd_with_ortho;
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
    pub nodata: Option<f32>,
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
                cogs.push(tiler.open_cog(h).await.map(|c| tiler.store.with_nodata(&c, p.nodata.map(f64::from)))?);
            }
            let same_crs = cogs[0].index.geo_keys.projected_cs_type == Some(p.dst_epsg)
                || (p.dst_epsg == 4326 && cogs[0].index.geo_keys.projected_cs_type.is_none());
            let resample = if same_crs { p.resampling } else { p.reproject };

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
                let raw = match render_crs_bbox_with_ortho(
                    tiler, &single, p.bbox, p.dst_crs, out_w, out_h, p.poly_mask,
                    &band_req, resample, OutputFormat::RawF32, p.nodata, None, None, true, p.unscale,
                    &OrthoOptions::default(),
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
                    let absent = p.nodata.or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::new(method, scene_nb, total_px, scene_integer)
                            .absent_as(absent)
                            .with_quality_expr(p.quality_expr)
                            .map_err(|e| TilerError::BadRequest(e.to_string()))?,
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
            fold_ref.add_le_bytes(&scene_bytes);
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

/// Composite each temporal window at `(lon, lat)` and evaluate `expr_raw` across epochs.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub async fn composite_windows_point<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    assets: &[AssetSpec],
    asset_names: &[String],
    asset_as_band: bool,
    expr_raw: &str,
    quality_expr: Option<&str>,
    nodata: Option<f32>,
    unscale: bool,
    lon: f64,
    lat: f64,
    mode: EpochFootprintMode,
    max_scenes_per_tile: usize,
) -> Result<(Vec<Value>, Vec<String>, Vec<String>, Vec<String>), TilerError> {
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
                let cog = match tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata.map(f64::from))) {
                    Ok(c) => c,
                    Err(_) => {
                        missed = true;
                        break;
                    }
                };
                let sampled = match sample_cog_points_at_ifd_with_ortho(
                    tiler, &cog, 0, &[(norm_lon, lat)], None, ResampleMode::Nearest, unscale, nodata, 0, &ortho,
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
                let (aplan, _) = asset_bands(spec, bands.len(), asset_as_band)
                    .map_err(TilerError::BadRequest)?;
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
                    let mut nf = Fold::<f64>::new(win.selection, nb, 1, false);
                    if let Some(nd) = nodata {
                        nf = nf.absent_as(f64::from(nd));
                    }
                    if let Some(qe) = quality_expr {
                        nf = nf.with_quality_expr(Some(qe)).map_err(|e| TilerError::BadRequest(e.to_string()))?;
                    }
                    fold.insert(nf)
                }
            };
            if raw_nb_opt == Some(nb) {
                any_hit = true;
                used_assets.push(format!("t{}:{item_label}", w_idx + 1));
                f.add(scene_vals.into_iter());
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

/// Encode raw `f32` band values into little-endian bytes, optionally wrapped as `.npy`.
pub fn encode_raw_f32_or_npy(
    values: &[f32],
    bands: usize,
    w: u32,
    h: u32,
    is_npy: bool,
    return_mask: bool,
) -> bytes::Bytes {
    let mut out = bytes::BytesMut::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let raw = out.freeze();
    if is_npy {
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, bands, w, h, return_mask)
    } else {
        raw
    }
}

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

/// Compute exact zonal polygon statistics over a temporal composite [`Selected`] buffer.
pub fn compute_temporal_feature_stats(
    selected: &Selected,
    expr_descs: &[String],
    out_w: u32,
    out_h: u32,
    wgs_b: [f64; 4],
    mask: &PolygonMask,
    stats_opts: &cogzilla_zonal::StatsOptions,
) -> Value {
    let n_px = (out_w as usize).saturating_mul(out_h as usize);
    let keys: Vec<String> = (0..selected.bands).map(|b| format!("b{}", b + 1)).collect();
    let plane_refs: Vec<(&str, &str, &[f32])> = (0..selected.bands)
        .map(|b| {
            let desc = expr_descs
                .get(b)
                .map(String::as_str)
                .unwrap_or(keys[b].as_str());
            (keys[b].as_str(), desc, &selected.values[b * n_px..(b + 1) * n_px])
        })
        .collect();
    cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
        &plane_refs,
        wgs_b,
        &CrsModel::Geographic,
        out_w as usize,
        out_h as usize,
        mask,
        stats_opts,
    )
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
#[allow(clippy::too_many_arguments)]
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
