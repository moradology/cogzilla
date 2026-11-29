//! Shared batch analytics handlers across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`:
//! - `POST /*/points` — Morton-ordered sparse block-grouped batch multi-point sampling (#733)

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{ArrayMeta, ZarrGeo, ZarrStore};

use crate::catalog::SceneCatalog;
use crate::engine::{EngineError, TileEngine};
use crate::stats::extract_geojson_crs;
use crate::stats::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd, sample_zarr_points,
};

use super::pixel_selection::{Fold, Selection};
use super::point_expr::Program as PointProgram;
use super::{
    ParsedQuery, expression_parts, load_mosaicjson, names_in_expression, open_query_urls,
    stac_entry_options,
};

/// Parse coordinate array from `POST /*/points` body:
/// - `{"coordinates": [[x, y], ...]}`
/// - GeoJSON `MultiPoint` (`{"type": "MultiPoint", "coordinates": [[x, y], ...]}`)
/// - GeoJSON `Point` (`{"type": "Point", "coordinates": [x, y]}`)
/// - GeoJSON `Feature` (`Point` or `MultiPoint`)
/// - GeoJSON `FeatureCollection` of `Point` / `MultiPoint` features
///
/// Also honors legacy GeoJSON `"crs"` member when `?coord_crs=` is omitted.
pub(super) fn parse_points_body(
    body_bytes: &[u8],
) -> Result<(Vec<[f64; 2]>, Option<CrsModel>), EngineError> {
    if body_bytes.is_empty() {
        return Err(EngineError::BadRequest(
            "expected JSON body with 'coordinates' array or GeoJSON Point/MultiPoint/FeatureCollection"
                .into(),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
    let body_crs = extract_geojson_crs(&val)?;

    let parse_xy = |pair: &serde_json::Value, idx: usize| -> Result<[f64; 2], EngineError> {
        let arr = pair.as_array().ok_or_else(|| {
            EngineError::BadRequest(format!("coordinates[{idx}] must be an [x, y] array"))
        })?;
        if arr.len() < 2 {
            return Err(EngineError::BadRequest(format!(
                "coordinates[{idx}] must have at least 2 numeric elements"
            )));
        }
        let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64()) else {
            return Err(EngineError::BadRequest(format!(
                "coordinates[{idx}] elements must be numeric"
            )));
        };
        Ok([x, y])
    };

    let parse_coord_list = |arr: &[serde_json::Value], out: &mut Vec<[f64; 2]>| -> Result<(), EngineError> {
        let cap = crate::config::Config::global().max_batch_points;
        if cap > 0 && out.len().saturating_add(arr.len()) > cap {
            return Err(EngineError::BadRequest(format!(
                "batch point count exceeds COGZILLA_MAX_BATCH_POINTS ({cap})"
            )));
        }
        for (i, item) in arr.iter().enumerate() {
            out.push(parse_xy(item, out.len() + i)?);
        }
        Ok(())
    };

    let mut coords = Vec::new();
    match val.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = val.get("coordinates").ok_or_else(|| {
                EngineError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            coords.push(parse_xy(c, 0)?);
        }
        Some("MultiPoint") => {
            let list = val
                .get("coordinates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    EngineError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
                })?;
            parse_coord_list(list, &mut coords)?;
        }
        Some("Feature") => {
            let geom = val.get("geometry").ok_or_else(|| {
                EngineError::BadRequest("GeoJSON Feature missing 'geometry'".into())
            })?;
            extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
        }
        Some("FeatureCollection") => {
            let feats = val
                .get("features")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    EngineError::BadRequest("GeoJSON FeatureCollection missing 'features' array".into())
                })?;
            for feat in feats {
                let geom = feat.get("geometry").unwrap_or(feat);
                extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
            }
        }
        Some(other) => {
            return Err(EngineError::BadRequest(format!(
                "unsupported geometry type '{other}' for /points (expected Point, MultiPoint, FeatureCollection, or {{\"coordinates\": [...]}})"
            )));
        }
        None => {
            let list = val
                .get("coordinates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    EngineError::BadRequest(
                        "body must contain 'coordinates': [[x, y], ...] or GeoJSON Point/MultiPoint/FeatureCollection"
                            .into(),
                    )
                })?;
            parse_coord_list(list, &mut coords)?;
        }
    }

    Ok((coords, body_crs))
}

fn extract_geom_coords(
    geom: &serde_json::Value,
    parse_xy: &impl Fn(&serde_json::Value, usize) -> Result<[f64; 2], EngineError>,
    parse_coord_list: &impl Fn(&[serde_json::Value], &mut Vec<[f64; 2]>) -> Result<(), EngineError>,
    out: &mut Vec<[f64; 2]>,
) -> Result<(), EngineError> {
    if geom.is_null() {
        return Err(EngineError::BadRequest(
            "null geometry not allowed in /points input".into(),
        ));
    }
    match geom.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = geom.get("coordinates").ok_or_else(|| {
                EngineError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            out.push(parse_xy(c, out.len())?);
            Ok(())
        }
        Some("MultiPoint") => {
            let list = geom
                .get("coordinates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    EngineError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
                })?;
            parse_coord_list(list, out)
        }
        Some(other) => Err(EngineError::BadRequest(format!(
            "unsupported Feature geometry '{other}' in /points (expected Point or MultiPoint)"
        ))),
        None => Err(EngineError::BadRequest(
            "GeoJSON geometry missing 'type'".into(),
        )),
    }
}

/// Apply `;`-separated `expression=` over every row in a sampled point matrix in full `f64`.
pub(super) fn apply_batch_expression(
    matrix: SampledPointMatrix,
    expr_raw: Option<&str>,
) -> Result<SampledPointMatrix, EngineError> {
    let Some(expr) = expr_raw else {
        return Ok(matrix);
    };
    let n_bands = matrix.band_names.len();
    let prog = PointProgram::parse(expr, n_bands).map_err(EngineError::BadRequest)?;
    let out_len = prog.len();
    let descs = prog.describe(&matrix.band_descriptions);
    let names: Vec<String> = (1..=out_len).map(|i| format!("b{i}")).collect();
    let mut rows = Vec::with_capacity(matrix.rows.len());
    for row in &matrix.rows {
        let mut out_row = Vec::with_capacity(out_len);
        for part in 0..out_len {
            out_row.push(prog.eval(part, row));
        }
        rows.push(out_row);
    }
    Ok(SampledPointMatrix {
        band_names: names,
        band_descriptions: descs,
        rows,
        blocks_fetched: matrix.blocks_fetched,
    })
}

pub(super) fn build_points_response_json(
    raw_coords: &[[f64; 2]],
    matrix: &SampledPointMatrix,
) -> serde_json::Value {
    serde_json::json!({
        "coordinates": raw_coords,
        "values": matrix.values_as_json_rows(),
        "band_names": matrix.band_names,
        "band_descriptions": matrix.band_descriptions,
    })
}

/// `POST /cog/points`
pub(super) async fn handle_cog_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = Arc::new(normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?);

    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let matrix = if cogs.len() == 1 {
        let band_sel = (pq.expr_raw.is_none() && !pq.bidx.is_empty()).then_some(pq.bidx.as_slice());
        let mut mat = sample_cog_points_at_ifd(
            engine,
            &cogs[0],
            0,
            &lonlat_pts,
            band_sel,
            pq.resample,
            pq.unscale,
            pq.nodata,
            cfg.max_batch_blocks,
        )
        .await?;
        if pq.expr_raw.is_some() {
            mat = apply_batch_expression(mat, pq.expr_raw.as_deref())?;
        }
        mat
    } else {
        let n = cogs.len();
        let mut set = tokio::task::JoinSet::new();
        for (idx, cog) in cogs.into_iter().enumerate() {
            let eng = Arc::clone(engine);
            let pts = Arc::clone(&lonlat_pts);
            let resample = pq.resample;
            let unscale = pq.unscale;
            let nodata = pq.nodata;
            let max_blocks = cfg.max_batch_blocks;
            set.spawn(async move {
                let mat = sample_cog_points_at_ifd(
                    &eng, &cog, 0, &pts, None, resample, unscale, nodata, max_blocks,
                )
                .await?;
                Ok::<_, EngineError>((idx, mat))
            });
        }
        let mut ordered: Vec<Option<SampledPointMatrix>> = vec![None; n];
        while let Some(res) = set.join_next().await {
            let (idx, mat) =
                res.map_err(|e| EngineError::BadRequest(format!("point worker failed: {e}")))??;
            ordered[idx] = Some(mat);
        }
        let mut rows: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; lonlat_pts.len()];
        let mut total_blocks = 0usize;
        for (idx, mat_opt) in ordered.into_iter().enumerate() {
            if let Some(mat) = mat_opt {
                total_blocks += mat.blocks_fetched;
                for (r_i, src_row) in mat.rows.iter().enumerate() {
                    if let Some(&v) = src_row.first() {
                        rows[r_i][idx] = v;
                    }
                }
            }
        }
        let names: Vec<String> = (1..=n).map(|i| format!("b{i}")).collect();
        let mut mat = SampledPointMatrix {
            band_names: names.clone(),
            band_descriptions: names,
            rows,
            blocks_fetched: total_blocks,
        };
        if pq.expr_raw.is_some() {
            mat = apply_batch_expression(mat, pq.expr_raw.as_deref())?;
        } else if !pq.bidx.is_empty() {
            mat = select_matrix_bands(mat, &pq.bidx)?;
        }
        mat
    };

    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

fn select_matrix_bands(
    matrix: SampledPointMatrix,
    bidx: &[u16],
) -> Result<SampledPointMatrix, EngineError> {
    let nb = matrix.band_names.len();
    for &b in bidx {
        if b == 0 || (b as usize) > nb {
            return Err(EngineError::BadRequest(format!(
                "band {b} out of range (dataset has {nb} bands)"
            )));
        }
    }
    let band_names: Vec<String> = bidx
        .iter()
        .map(|&b| matrix.band_names[(b - 1) as usize].clone())
        .collect();
    let band_descriptions: Vec<String> = bidx
        .iter()
        .map(|&b| matrix.band_descriptions[(b - 1) as usize].clone())
        .collect();
    let rows: Vec<Vec<f64>> = matrix
        .rows
        .iter()
        .map(|r| bidx.iter().map(|&b| r[(b - 1) as usize]).collect())
        .collect();
    Ok(SampledPointMatrix {
        band_names,
        band_descriptions,
        rows,
        blocks_fetched: matrix.blocks_fetched,
    })
}

/// `POST /stac/points`
pub(super) async fn handle_stac_points(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = Arc::new(normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?);

    let item = stac_source.load(engine).await?;
    let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
        engine,
        &item,
        &pq.assets,
        pq.expr_raw.as_deref(),
        pq.nodata,
    )
    .await?;
    let entry_opts = stac_entry_options(pq, &names);
    let named = stac_prefix == "stac"
        && names.len() > 1
        && pq
            .expr_raw
            .as_deref()
            .is_some_and(|expr| names_in_expression(expr, &names));
    if named && entry_opts.iter().any(|(own, _)| own.is_some()) {
        return Err(EngineError::BadRequest(
            "an expression over the results of the assets' own band math takes b1..bn, not asset names".into(),
        ));
    }

    let single_pick: Option<Vec<u16>> = match entry_opts.as_slice() {
        [(None, Some(sel))] if rewritten_expr.is_some() => Some(sel.clone()),
        _ => None,
    };
    let single_asset_expr = names.len() == 1
        && rewritten_expr.is_some()
        && (single_pick.is_some()
            || entry_opts
                .iter()
                .all(|(own, sel)| own.is_none() && sel.is_none()));

    let n_assets = names.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, cog) in cogs.into_iter().enumerate() {
        let eng = Arc::clone(engine);
        let pts = Arc::clone(&lonlat_pts);
        let resample = pq.resample;
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        let max_blocks = cfg.max_batch_blocks;
        let sel = if !single_asset_expr {
            entry_opts[idx].1.clone()
        } else {
            None
        };
        set.spawn(async move {
            let mat = sample_cog_points_at_ifd(
                &eng,
                &cog,
                0,
                &pts,
                sel.as_deref(),
                resample,
                unscale,
                nodata,
                max_blocks,
            )
            .await?;
            Ok::<_, EngineError>((idx, mat))
        });
    }
    let mut ordered: Vec<Option<SampledPointMatrix>> = vec![None; n_assets];
    while let Some(res) = set.join_next().await {
        let (idx, mat) =
            res.map_err(|e| EngineError::BadRequest(format!("STAC point worker failed: {e}")))??;
        ordered[idx] = Some(mat);
    }

    // Stack asset columns cleanly across all points, matching GET /stac/point conventions.
    let n_pts = lonlat_pts.len();
    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut stack_descs: Vec<String> = Vec::new();
    let mut stacked_bands: Vec<Vec<u16>> = Vec::with_capacity(n_assets);
    let mut total_blocks = 0usize;

    for ((name, mat_opt), (own, sel)) in names.iter().zip(ordered).zip(&entry_opts) {
        let mat = mat_opt.expect("asset result slot populated");
        total_blocks += mat.blocks_fetched;
        let mut on_stack = Vec::new();
        let nb = mat.band_names.len();
        if pq.asset_as_band {
            let gives = match (own.as_deref(), sel.as_deref()) {
                (Some(own), _) => expression_parts(own).count(),
                (None, Some(sel)) => sel.len(),
                (None, None) => nb,
            };
            if gives > 1 {
                return Err(EngineError::BadRequest(format!(
                    "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
                )));
            }
        }
        if !single_asset_expr && let Some(own_expr) = own.as_deref() {
            let prog = PointProgram::parse(own_expr, nb).map_err(EngineError::BadRequest)?;
            for (r_i, row) in mat.rows.iter().enumerate() {
                for part in 0..prog.len() {
                    stack_rows[r_i].push(prog.eval(part, row));
                }
            }
            for part_str in expression_parts(own_expr) {
                stack_descs.push(format!("{name}_{part_str}"));
                on_stack.push(0);
            }
        } else {
            let keep_cols: usize = if pq.asset_as_band && single_pick.is_none() {
                nb.min(1)
            } else {
                nb
            };
            for c in 0..keep_cols {
                let desc = if pq.asset_as_band {
                    name.clone()
                } else if let Some(sel) = sel.as_deref()
                    && !single_asset_expr
                {
                    format!("{name}_b{}", sel[c])
                } else {
                    format!("{name}_b{}", c + 1)
                };
                stack_descs.push(desc);
                let orig_b = if let Some(sel) = sel.as_deref()
                    && !single_asset_expr
                {
                    sel[c]
                } else {
                    (c + 1) as u16
                };
                on_stack.push(orig_b);
            }
            for (r_i, row) in mat.rows.iter().enumerate() {
                stack_rows[r_i].extend_from_slice(&row[..keep_cols]);
            }
        }
        stacked_bands.push(on_stack);
    }

    let effective_expr = match pq.expr_raw.as_deref() {
        Some(expr) if named => {
            let mut at = 0usize;
            let offsets: Vec<usize> = stacked_bands
                .iter()
                .map(|b| {
                    let first = at;
                    at += b.len();
                    first
                })
                .collect();
            Some(crate::stac::rewrite_stac_expr_to(
                expr,
                &names,
                |asset, name, band| {
                    let place = match band {
                        None => Some(0),
                        Some(k) => stacked_bands[asset - 1]
                            .iter()
                            .position(|&b| usize::from(b) == k),
                    };
                    place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
                        EngineError::BadRequest(format!(
                            "band {} of asset '{name}' is not read",
                            band.unwrap_or(0)
                        ))
                    })
                },
            )?)
        }
        _ => rewritten_expr,
    };

    let stack_names: Vec<String> = (1..=stack_descs.len()).map(|i| format!("b{i}")).collect();
    let mut matrix = SampledPointMatrix {
        band_names: stack_names,
        band_descriptions: stack_descs,
        rows: stack_rows,
        blocks_fetched: total_blocks,
    };

    if let Some(ref expr_str) = effective_expr {
        if let Some(sel) = single_pick {
            matrix = select_matrix_bands(matrix, &sel)?;
        }
        matrix = apply_batch_expression(matrix, Some(expr_str))?;
    } else if !pq.bidx.is_empty() && entry_opts.iter().all(|(o, s)| o.is_none() && s.is_none()) {
        matrix = select_matrix_bands(matrix, &pq.bidx)?;
    }

    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /mosaicjson/points` — groups coordinates per intersecting scene, reads each scene ONCE
/// in Morton block order, and aggregates overlapping scenes using `?pixel_selection=`.
pub(super) async fn handle_mosaic_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let u = pq
        .urls
        .first()
        .cloned()
        .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let mj = load_mosaicjson(engine, &u).await?;

    let n_pts = lonlat_pts.len();
    // Map each distinct scene asset URL -> list of `(point_idx, (lon, lat))`
    let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
    let mut point_scene_order: Vec<Vec<String>> = vec![Vec::new(); n_pts];
    let mut ordered_assets: Vec<String> = Vec::new();
    let mut seen_assets: HashSet<String> = HashSet::new();

    for (idx, &(lon, lat)) in lonlat_pts.iter().enumerate() {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            continue;
        }
        let (mx, my) = if pq.coord_crs_3857 {
            (raw_coords[idx][0], raw_coords[idx][1])
        } else {
            cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat)
        };
        let urls = mj.query_bbox_3857(mx, my, mx, my);
        for asset_url in urls.into_iter().take(16) {
            if seen_assets.insert(asset_url.clone()) {
                ordered_assets.push(asset_url.clone());
            }
            asset_point_indices
                .entry(asset_url.clone())
                .or_default()
                .push(idx);
            point_scene_order[idx].push(asset_url);
        }
    }

    if ordered_assets.is_empty() {
        let mut empty = SampledPointMatrix::empty(vec!["b1".into()], vec!["b1".into()], n_pts);
        if pq.pixel_selection == Selection::Count {
            empty.rows = vec![vec![0.0]; n_pts];
        }
        let body = build_points_response_json(&raw_coords, &empty);
        return Ok((Bytes::from(body.to_string()), "application/json"));
    }

    // Open and batch-sample each unique scene COG once for only its intersecting points!
    let band_sel = (pq.expr_raw.is_none() && !pq.bidx.is_empty()).then_some(pq.bidx.as_slice());
    let mut asset_samples: HashMap<String, SampledPointMatrix> = HashMap::new();
    let mut total_blocks = 0usize;
    let mut last_open_err: Option<EngineError> = None;
    let mut opened_any = false;
    let mut ref_names: Option<(Vec<String>, Vec<String>)> = None;

    for asset_url in ordered_assets {
        let pt_idxs = &asset_point_indices[&asset_url];
        let sub_pts: Vec<(f64, f64)> = pt_idxs.iter().map(|&i| lonlat_pts[i]).collect();
        let cog = match engine
            .store
            .open_uri(&asset_url)
            .await
            .map(|c| engine.store.with_nodata(&c, pq.nodata))
        {
            Ok(c) => {
                opened_any = true;
                c
            }
            Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
            Err(e) => {
                last_open_err = Some(crate::engine::asset_fetch_error(&asset_url, e));
                continue;
            }
        };
        let mat = sample_cog_points_at_ifd(
            engine,
            &cog,
            0,
            &sub_pts,
            band_sel,
            pq.resample,
            pq.unscale,
            pq.nodata,
            cfg.max_batch_blocks,
        )
        .await?;
        total_blocks += mat.blocks_fetched;
        if ref_names.is_none() {
            ref_names = Some((mat.band_names.clone(), mat.band_descriptions.clone()));
        }
        asset_samples.insert(asset_url, mat);
    }

    if !opened_any
        && let Some(err) = last_open_err
    {
        return Err(err);
    }

    let (mut band_names, mut band_descriptions) =
        ref_names.unwrap_or_else(|| (vec!["b1".into()], vec!["b1".into()]));
    let raw_nb = band_names.len().max(1);
    if pq.pixel_selection.by_last_band() && raw_nb < 2 {
        return Err(EngineError::BadRequest(
            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
        ));
    }

    // Fold each point independently across its ordered overlapping scenes via `Fold<f64>`.
    let mut scene_local_pos: HashMap<String, HashMap<usize, usize>> = HashMap::new();
    for (url, idxs) in &asset_point_indices {
        let mut m = HashMap::with_capacity(idxs.len());
        for (slot, &pt_i) in idxs.iter().enumerate() {
            m.insert(pt_i, slot);
        }
        scene_local_pos.insert(url.clone(), m);
    }

    let out_nb = if pq.pixel_selection == Selection::Count {
        band_names = vec!["count".into()];
        band_descriptions = vec!["count".into()];
        1
    } else if pq.pixel_selection.by_last_band() {
        band_names.truncate(raw_nb - 1);
        band_descriptions.truncate(raw_nb - 1);
        raw_nb - 1
    } else {
        raw_nb
    };

    let mut out_rows: Vec<Vec<f64>> = Vec::with_capacity(n_pts);
    for (pt_i, scene_urls) in point_scene_order.iter().enumerate() {
        let mut fold = Fold::<f64>::new(pq.pixel_selection, raw_nb, 1, false);
        if let Some(nd) = pq.nodata {
            fold = fold.absent_as(f64::from(nd));
        }
        for url in scene_urls {
            if let Some(mat) = asset_samples.get(url)
                && let Some(&local_i) = scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
            {
                let row = &mat.rows[local_i];
                if row.len() == raw_nb {
                    fold.add(row.iter().copied());
                    if fold.is_done() {
                        break;
                    }
                }
            }
        }
        let folded = match fold.finish() {
            Some(sel) => sel.values,
            None => {
                if pq.pixel_selection == Selection::Count {
                    vec![0.0]
                } else {
                    vec![f64::NAN; out_nb]
                }
            }
        };
        out_rows.push(folded);
    }

    let mut matrix = SampledPointMatrix {
        band_names,
        band_descriptions,
        rows: out_rows,
        blocks_fetched: total_blocks,
    };
    if pq.expr_raw.is_some() {
        matrix = apply_batch_expression(matrix, pq.expr_raw.as_deref())?;
    }
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// Shared Zarr batch point sampler invoked from `zarr::stats` (`POST /zarr/points`).
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_zarr_points_from_parts(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    band_idx: Option<u64>,
    coord_crs: Option<&CrsModel>,
    resample: cogzilla_kernel::ResampleMode,
    unscale: bool,
    nodata: Option<f32>,
    expression: Option<&str>,
    body_bytes: &[u8],
) -> Result<serde_json::Value, EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = coord_crs.or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let mat = sample_zarr_points(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        band_idx,
        &lonlat_pts,
        resample,
        unscale,
        nodata,
        cfg.max_batch_blocks,
    )
    .await
    .map_err(super::zarr::zarr_err_to_engine_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    Ok(build_points_response_json(&raw_coords, &mat))
}
