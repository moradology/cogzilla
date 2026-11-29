//! Shared batch analytics handlers across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`:
//! - `POST /*/points` — Morton-ordered sparse block-grouped batch multi-point sampling (#733)

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{ArrayMeta, ZarrGeo, ZarrStore};

use cogzilla_catalog::catalog::SceneCatalog;
use crate::engine::{EngineError, TileEngine};
use crate::stats::extract_geojson_crs;
use crate::stats::point_batch::sample_cog_points_at_ifd;
use crate::stats::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd_with_ortho,
    sample_zarr_points,
};
use cogzilla_tiler::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, normalize_profile_parts, parse_profile_body, parse_profile_params,
    select_cog_profile_ifd,
};

use super::mosaicjson::catalog_query_from_pq;
use cogzilla_catalog::pixel_selection::{Fold, Selection};
use cogzilla_catalog::point_expr::Program as PointProgram;
use super::{
    ParsedQuery, expression_parts, names_in_expression, open_query_urls, prepare_mosaic_pq,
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

fn expand_batch_spectral_presets(expr: &str, n_bands: usize) -> Result<String, EngineError> {
    use cogzilla_kernel::SpectralExpr;

    let mut out = Vec::new();
    for part in expression_parts(expr) {
        if let Some(preset) = SpectralExpr::from_str_opt(part) {
            let need = preset.required_bands();
            if n_bands < need {
                return Err(EngineError::BadRequest(format!(
                    "spectral expression '{part}' requires {need} bands, got {n_bands}"
                )));
            }
            let expanded = match preset {
                SpectralExpr::Db => "10.0*log10(b1)",
                SpectralExpr::SarRgb => {
                    "10.0*log10(b1);10.0*log10(b2);10.0*log10(b1)-10.0*log10(b2)"
                }
                SpectralExpr::NormalizedDiff => "(b1-b2)/(b1+b2)",
                SpectralExpr::Savi => "1.5*(b1-b2)/(b1+b2+0.5)",
                SpectralExpr::Ratio => "b1/b2",
                SpectralExpr::Diff => "b1-b2",
                SpectralExpr::Evi => "2.5*(b1-b2)/(b1+6.0*b2-7.5*b3+1.0)",
                SpectralExpr::Evi2 => "2.5*(b1-b2)/(b1+2.4*b2+1.0)",
                SpectralExpr::Msavi => "0.5*(2.0*b1+1.0-sqrt((2.0*b1+1.0)**2-8.0*(b1-b2)))",
                SpectralExpr::Rvi => "4.0*b2/(b1+b2)",
                SpectralExpr::Bsi => "((b1+b2)-(b3+b4))/((b1+b2)+(b3+b4))",
            };
            out.push(expanded.to_string());
        } else {
            out.push(part.to_string());
        }
    }
    if out.is_empty() {
        return Err(EngineError::BadRequest("empty expression".into()));
    }
    Ok(out.join(";"))
}

/// Apply `;`-separated `expression=` (including [`SpectralExpr`] presets) over every row in a
/// sampled point matrix in full `f64`.
pub(super) fn apply_batch_expression(
    matrix: SampledPointMatrix,
    expr_raw: Option<&str>,
) -> Result<SampledPointMatrix, EngineError> {
    let Some(expr) = expr_raw else {
        return Ok(matrix);
    };
    let n_bands = matrix.band_names.len();
    let expanded = expand_batch_spectral_presets(expr, n_bands)?;
    let prog = PointProgram::parse(&expanded, n_bands).map_err(EngineError::BadRequest)?;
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
        in_bounds_points: matrix.in_bounds_points,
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

pub(super) fn build_profile_response_json(
    prof: &DiscretizedProfile,
    matrix: &SampledPointMatrix,
) -> Result<serde_json::Value, EngineError> {
    if prof.lonlat_pts.is_empty() || matrix.in_bounds_points == 0 {
        return Err(EngineError::NotFound(
            "profile transect is completely outside dataset bounds".into(),
        ));
    }
    let coords: Vec<[f64; 2]> = prof
        .lonlat_pts
        .iter()
        .map(|&(lon, lat)| [lon, lat])
        .collect();
    let mut obj = serde_json::json!({
        "length_m": prof.length_m,
        "distances_m": prof.distances_m,
        "coordinates": coords,
        "values": matrix.values_as_json_rows(),
        "band_names": matrix.band_names,
        "band_descriptions": matrix.band_descriptions,
    });
    if let Some(ref breaks) = prof.part_breaks {
        obj["part_breaks"] = serde_json::json!(breaks);
    }
    Ok(obj)
}

async fn sample_cog_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    cogs: Vec<Arc<OpenedCog>>,
    lonlat_pts: Arc<Vec<(f64, f64)>>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, EngineError> {
    let cfg = crate::config::Config::global();
    let ortho = pq.ortho_options();
    if cogs.len() == 1 {
        let band_sel = (pq.expr_raw.is_none() && !pq.bidx.is_empty()).then_some(pq.bidx.as_slice());
        let ifd_idx = match ds_m {
            Some(d) if d > 0.0 => {
                let crs = engine.get_or_build_crs(&cogs[0])?;
                select_cog_profile_ifd(&cogs[0], &crs, d)
            }
            _ => 0,
        };
        let mut mat = sample_cog_points_at_ifd_with_ortho(
            engine,
            &cogs[0],
            ifd_idx,
            &lonlat_pts,
            band_sel,
            resample,
            pq.unscale,
            pq.nodata,
            cfg.max_batch_blocks,
            &ortho,
        )
        .await?;
        if pq.expr_raw.is_some() {
            mat = apply_batch_expression(mat, pq.expr_raw.as_deref())?;
        }
        Ok(mat)
    } else {
        let n = cogs.len();
        let mut set = tokio::task::JoinSet::new();
        for (idx, cog) in cogs.into_iter().enumerate() {
            let eng = Arc::clone(engine);
            let pts = Arc::clone(&lonlat_pts);
            let unscale = pq.unscale;
            let nodata = pq.nodata;
            let max_blocks = cfg.max_batch_blocks;
            let ortho_i = ortho.clone();
            set.spawn(async move {
                let ifd_idx = match ds_m {
                    Some(d) if d > 0.0 => {
                        let crs = eng.get_or_build_crs(&cog)?;
                        select_cog_profile_ifd(&cog, &crs, d)
                    }
                    _ => 0,
                };
                let mat = sample_cog_points_at_ifd_with_ortho(
                    &eng, &cog, ifd_idx, &pts, None, resample, unscale, nodata, max_blocks, &ortho_i,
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
        let mut max_in_bounds = 0usize;
        for (idx, mat_opt) in ordered.into_iter().enumerate() {
            if let Some(mat) = mat_opt {
                total_blocks += mat.blocks_fetched;
                max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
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
            in_bounds_points: max_in_bounds,
        };
        if pq.expr_raw.is_some() {
            mat = apply_batch_expression(mat, pq.expr_raw.as_deref())?;
        } else if !pq.bidx.is_empty() {
            mat = select_matrix_bands(mat, &pq.bidx)?;
        }
        Ok(mat)
    }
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
    let matrix = sample_cog_matrix(engine, pq, cogs, lonlat_pts, pq.resample, None).await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /cog/profile`
pub(super) async fn handle_cog_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let resample_explicit = pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let ifd0 = cogs[0].index.full_res();
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, None)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };
    let pts = Arc::new(prof.lonlat_pts.clone());
    let matrix = sample_cog_matrix(engine, pq, cogs, pts, params.resample, ds_m).await?;
    let body = build_profile_response_json(&prof, &matrix)?;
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
        in_bounds_points: matrix.in_bounds_points,
    })
}

async fn sample_stac_matrix(
    engine: &Arc<TileEngine>,
    stac_prefix: &str,
    pq: &ParsedQuery,
    names: Vec<String>,
    cogs: Vec<Arc<OpenedCog>>,
    rewritten_expr: Option<String>,
    lonlat_pts: Arc<Vec<(f64, f64)>>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, EngineError> {
    let cfg = crate::config::Config::global();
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
    let ortho = pq.ortho_options();
    let mut set = tokio::task::JoinSet::new();
    for (idx, cog) in cogs.into_iter().enumerate() {
        let eng = Arc::clone(engine);
        let pts = Arc::clone(&lonlat_pts);
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        let max_blocks = cfg.max_batch_blocks;
        let ortho_i = ortho.clone();
        let sel = if !single_asset_expr {
            entry_opts[idx].1.clone()
        } else {
            None
        };
        set.spawn(async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = eng.get_or_build_crs(&cog)?;
                    select_cog_profile_ifd(&cog, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd_with_ortho(
                &eng,
                &cog,
                ifd_idx,
                &pts,
                sel.as_deref(),
                resample,
                unscale,
                nodata,
                max_blocks,
                &ortho_i,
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

    let n_pts = lonlat_pts.len();
    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut stack_descs: Vec<String> = Vec::new();
    let mut stacked_bands: Vec<Vec<u16>> = Vec::with_capacity(n_assets);
    let mut total_blocks = 0usize;
    let mut max_in_bounds = 0usize;

    for ((name, mat_opt), (own, sel)) in names.iter().zip(ordered).zip(&entry_opts) {
        let mat = mat_opt.expect("asset result slot populated");
        total_blocks += mat.blocks_fetched;
        max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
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
        in_bounds_points: max_in_bounds,
    };

    if let Some(ref expr_str) = effective_expr {
        if let Some(sel) = single_pick {
            matrix = select_matrix_bands(matrix, &sel)?;
        }
        matrix = apply_batch_expression(matrix, Some(expr_str))?;
    } else if !pq.bidx.is_empty() && entry_opts.iter().all(|(o, s)| o.is_none() && s.is_none()) {
        matrix = select_matrix_bands(matrix, &pq.bidx)?;
    }
    Ok(matrix)
}

/// Multi-epoch STAC matrix sampler for `POST /stac/points` and `POST /stac/profile`.
#[allow(clippy::too_many_arguments)]
async fn sample_multi_epoch_stac_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    items: &[Arc<crate::stac::StacItem>],
    lonlat_pts: Arc<Vec<(f64, f64)>>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, EngineError> {
    let cfg = crate::config::Config::global();
    let plan = crate::stac::plan_multi_epoch_stac(
        items,
        &pq.asset_entries,
        &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(),
        &pq.bidx,
    )?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        items,
        &plan,
        pq.zarr_variable.as_deref(),
        pq.zarr_group.as_deref(),
        &pq.zarr_sel,
        pq.zarr_decode_times,
        pq.nodata,
        false,
    )
    .await?;
    let cogs = match resolved {
        crate::stac::ResolvedAssets::AllCog(cogs) => cogs,
        crate::stac::ResolvedAssets::Mixed(_) => {
            return Err(EngineError::BadRequest(
                "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
            ));
        }
    };

    let n_sels = cogs.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, (cog, sel)) in cogs.iter().zip(&plan.selections).enumerate() {
        let eng = Arc::clone(engine);
        let cog_c = Arc::clone(cog);
        let pts = Arc::clone(&lonlat_pts);
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        let max_blocks = cfg.max_batch_blocks;
        let bidx_sel = sel.explicit_bidx.clone();
        set.spawn(async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = eng.get_or_build_crs(&cog_c)?;
                    select_cog_profile_ifd(&cog_c, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(
                &eng,
                &cog_c,
                ifd_idx,
                &pts,
                bidx_sel.as_deref(),
                resample,
                unscale,
                nodata,
                max_blocks,
            )
            .await?;
            Ok::<_, EngineError>((idx, mat))
        });
    }
    let mut ordered: Vec<Option<SampledPointMatrix>> = vec![None; n_sels];
    while let Some(res) = set.join_next().await {
        let (idx, mat) =
            res.map_err(|e| EngineError::BadRequest(format!("STAC point worker failed: {e}")))??;
        ordered[idx] = Some(mat);
    }

    let poly_assets: Vec<crate::stac::StacRasterAsset> = cogs
        .into_iter()
        .map(crate::stac::StacRasterAsset::Cog)
        .collect();
    let (_expanded, _slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(
            items,
            &plan,
            poly_assets,
            pq.expr_raw.as_deref(),
            pq.asset_as_band,
        )?;

    let n_pts = lonlat_pts.len();
    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut total_blocks = 0usize;
    // Track per-point validity for each selection so Intersection vs Union mode accurately
    // reports whether points fall within all referenced epochs (or at least one for `where()`).
    let mut per_point_valid_epochs: Vec<Vec<usize>> = vec![Vec::new(); n_pts];

    for (sel, mat_opt) in plan.selections.iter().zip(ordered) {
        let mat = mat_opt.expect("selection matrix populated");
        total_blocks += mat.blocks_fetched;
        for (pt_i, row) in mat.rows.iter().enumerate() {
            if row.iter().any(|v| v.is_finite())
                && !per_point_valid_epochs[pt_i].contains(&sel.epoch_1based)
            {
                per_point_valid_epochs[pt_i].push(sel.epoch_1based);
            }
            stack_rows[pt_i].extend_from_slice(row);
        }
    }

    let in_bounds_points = per_point_valid_epochs
        .iter()
        .filter(|valid| match plan.footprint_mode {
            crate::stac::EpochFootprintMode::Intersection => {
                plan.referenced_epochs.iter().all(|e| valid.contains(e))
            }
            crate::stac::EpochFootprintMode::Union => !valid.is_empty(),
        })
        .count();

    let band_names: Vec<String> = (1..=slot_descriptions.len())
        .map(|i| format!("b{i}"))
        .collect();
    let mut matrix = SampledPointMatrix {
        band_names,
        band_descriptions: slot_descriptions,
        rows: stack_rows,
        blocks_fetched: total_blocks,
        in_bounds_points,
    };
    if let Some(ref expr_str) = rewritten_expr {
        matrix = apply_batch_expression(matrix, Some(expr_str))?;
    }
    Ok(matrix)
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

    let items = stac_source.load_epochs(engine).await?;
    let matrix = if items.len() > 1 {
        sample_multi_epoch_stac_matrix(engine, pq, &items, lonlat_pts, pq.resample, None).await?
    } else {
        let item = items.into_iter().next().unwrap();
        let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
            engine,
            &item,
            &pq.assets,
            pq.expr_raw.as_deref(),
            pq.nodata,
        )
        .await?;
        sample_stac_matrix(
            engine,
            stac_prefix,
            pq,
            names,
            cogs,
            rewritten_expr,
            lonlat_pts,
            pq.resample,
            None,
        )
        .await?
    };
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /stac/profile`
pub(super) async fn handle_stac_profile(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let resample_explicit = pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let items = stac_source.load_epochs(engine).await?;
    if items.len() > 1 {
        let (prof, ds_m) = match params.sampling {
            ProfileSampling::NativeGrid => {
                let plan = crate::stac::plan_multi_epoch_stac(
                    &items,
                    &pq.asset_entries,
                    &pq.asset_bidx_by_name,
                    pq.expr_raw.as_deref(),
                    &pq.bidx,
                )?;
                let resolved = crate::stac::open_multi_epoch_assets(
                    engine,
                    &items,
                    &plan,
                    pq.zarr_variable.as_deref(),
                    pq.zarr_group.as_deref(),
                    &pq.zarr_sel,
                    pq.zarr_decode_times,
                    pq.nodata,
                    false,
                )
                .await?;
                let ref_cog = match &resolved {
                    crate::stac::ResolvedAssets::AllCog(cogs) => cogs.first().cloned(),
                    crate::stac::ResolvedAssets::Mixed(_) => None,
                }
                .ok_or_else(|| {
                    EngineError::NotFound("no matching STAC COG assets resolved for profile".into())
                })?;
                let crs = engine.get_or_build_crs(&ref_cog)?;
                let ifd0 = ref_cog.index.full_res();
                let p = discretize_native_profile(
                    &norm_parts,
                    is_multi,
                    &crs,
                    &ifd0.pixel_to_crs,
                    ifd0.width,
                    ifd0.height,
                    MAX_PROFILE_OUTPUT_SAMPLES,
                )?;
                (p, None)
            }
            sampling => {
                let p = discretize_geodesic_profile(
                    &norm_parts,
                    is_multi,
                    &sampling,
                    MAX_PROFILE_OUTPUT_SAMPLES,
                )?;
                let step = p.avg_step_m();
                (p, Some(step))
            }
        };
        let pts = Arc::new(prof.lonlat_pts.clone());
        let matrix = sample_multi_epoch_stac_matrix(
            engine,
            pq,
            &items,
            pts,
            params.resample,
            ds_m,
        )
        .await?;
        let body = build_profile_response_json(&prof, &matrix)?;
        return Ok((Bytes::from(body.to_string()), "application/json"));
    }

    let item = items.into_iter().next().unwrap();
    let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
        engine,
        &item,
        &pq.assets,
        pq.expr_raw.as_deref(),
        pq.nodata,
    )
    .await?;
    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let ref_cog = cogs.first().ok_or_else(|| {
                EngineError::NotFound("no matching STAC assets resolved for profile".into())
            })?;
            let crs = engine.get_or_build_crs(ref_cog)?;
            let ifd0 = ref_cog.index.full_res();
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, None)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };
    let pts = Arc::new(prof.lonlat_pts.clone());
    let matrix = sample_stac_matrix(
        engine,
        stac_prefix,
        pq,
        names,
        cogs,
        rewritten_expr,
        pts,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json"))
}

async fn sample_mosaic_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    lonlat_pts: &[(f64, f64)],
    raw_3857_coords: Option<&[[f64; 2]]>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, EngineError> {
    let cfg = crate::config::Config::global();
    let eff_pq = prepare_mosaic_pq(pq)?;
    let pq = &eff_pq;
    let n_pts = lonlat_pts.len();
    let allow_flat_fallback = !catalog.supports_named_assets();
    let mut asset_point_indices: HashMap<String, Vec<usize>> = HashMap::new();
    let mut asset_seen_pts: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut point_scene_order: Vec<Vec<Vec<String>>> = vec![Vec::new(); n_pts];
    let mut ordered_assets: Vec<String> = Vec::new();
    let mut seen_assets: HashSet<String> = HashSet::new();

    for (idx, &(lon, lat)) in lonlat_pts.iter().enumerate() {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            continue;
        }
        let (mx, my) = if let Some(raw_3857) = raw_3857_coords
            && pq.coord_crs_3857
        {
            (raw_3857[idx][0], raw_3857[idx][1])
        } else {
            cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat)
        };
        let q = catalog_query_from_pq(pq, [mx, my, mx, my], None);
        let scenes = catalog.query_scenes_3857_async(&q).await?;
        let mut kept_scenes = 0usize;
        for scene in scenes {
            let Some(hrefs) = scene.resolve_hrefs(&pq.assets, allow_flat_fallback) else {
                continue;
            };
            if hrefs.is_empty() {
                continue;
            }
            for asset_url in &hrefs {
                if seen_assets.insert(asset_url.clone()) {
                    ordered_assets.push(asset_url.clone());
                }
                if asset_seen_pts.entry(asset_url.clone()).or_default().insert(idx) {
                    asset_point_indices
                        .entry(asset_url.clone())
                        .or_default()
                        .push(idx);
                }
            }
            point_scene_order[idx].push(hrefs);
            kept_scenes += 1;
            if kept_scenes >= 16 {
                break;
            }
        }
    }

    if ordered_assets.is_empty() {
        let mut empty = SampledPointMatrix::empty(vec!["b1".into()], vec!["b1".into()], n_pts);
        if pq.pixel_selection == Selection::Count {
            empty.rows = vec![vec![0.0]; n_pts];
        }
        return Ok(empty);
    }

    let is_multi_asset_scene = point_scene_order
        .iter()
        .flatten()
        .any(|scene| scene.len() > 1);
    let single_band_slice = [1u16];
    let band_sel = if is_multi_asset_scene {
        Some(single_band_slice.as_slice())
    } else if pq.expr_raw.is_none() && !pq.bidx.is_empty() {
        Some(pq.bidx.as_slice())
    } else {
        None
    };
    let ortho = pq.ortho_options();
    let mut asset_samples: HashMap<String, SampledPointMatrix> = HashMap::new();
    let mut total_blocks = 0usize;
    let mut max_in_bounds = 0usize;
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
        let ifd_idx = match ds_m {
            Some(d) if d > 0.0 => {
                let crs = engine.get_or_build_crs(&cog)?;
                select_cog_profile_ifd(&cog, &crs, d)
            }
            _ => 0,
        };
        let mat = sample_cog_points_at_ifd_with_ortho(
            engine,
            &cog,
            ifd_idx,
            &sub_pts,
            band_sel,
            resample,
            pq.unscale,
            pq.nodata,
            cfg.max_batch_blocks,
            &ortho,
        )
        .await?;
        total_blocks += mat.blocks_fetched;
        max_in_bounds = max_in_bounds.max(mat.in_bounds_points);
        if !is_multi_asset_scene && ref_names.is_none() {
            ref_names = Some((mat.band_names.clone(), mat.band_descriptions.clone()));
        }
        asset_samples.insert(asset_url, mat);
    }

    if !opened_any
        && let Some(err) = last_open_err
    {
        return Err(err);
    }

    let (mut band_names, mut band_descriptions) = if is_multi_asset_scene {
        let n_assets = pq.assets.len().max(
            point_scene_order
                .iter()
                .flatten()
                .map(Vec::len)
                .max()
                .unwrap_or(1),
        );
        let bnames: Vec<String> = (1..=n_assets).map(|i| format!("b{i}")).collect();
        let bdescs: Vec<String> = (0..n_assets)
            .map(|i| {
                pq.assets
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1))
            })
            .collect();
        (bnames, bdescs)
    } else {
        ref_names.unwrap_or_else(|| (vec!["b1".into()], vec!["b1".into()]))
    };
    let raw_nb = band_names.len().max(1);
    if pq.pixel_selection.by_last_band() && raw_nb < 2 {
        return Err(EngineError::BadRequest(
            "lastbandlow/lastbandhigh pixel_selection requires at least 2 bands".into(),
        ));
    }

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
    for (pt_i, scenes) in point_scene_order.iter().enumerate() {
        let mut fold = Fold::<f64>::new(pq.pixel_selection, raw_nb, 1, false);
        if let Some(nd) = pq.nodata {
            fold = fold.absent_as(f64::from(nd));
        }
        for scene_hrefs in scenes {
            if scene_hrefs.len() == 1 {
                let url = &scene_hrefs[0];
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
            } else if scene_hrefs.len() == raw_nb {
                let mut stacked = Vec::with_capacity(raw_nb);
                let mut ok = true;
                for url in scene_hrefs {
                    if let Some(mat) = asset_samples.get(url)
                        && let Some(&local_i) =
                            scene_local_pos.get(url).and_then(|m| m.get(&pt_i))
                        && let Some(&v) = mat.rows[local_i].first()
                    {
                        stacked.push(v);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && stacked.len() == raw_nb {
                    fold.add(stacked.into_iter());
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
        in_bounds_points: max_in_bounds,
    };
    if pq.expr_raw.is_some() {
        matrix = apply_batch_expression(matrix, pq.expr_raw.as_deref())?;
    }
    Ok(matrix)
}

/// `POST /mosaicjson/points` and `POST /mosaic/{name}/points` — groups coordinates per intersecting
/// scene, reads each asset ONCE in Morton block order, and aggregates overlapping scenes using
/// `?pixel_selection=`.
pub(super) async fn handle_mosaic_catalog_points(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let matrix = sample_mosaic_matrix(
        engine,
        pq,
        catalog,
        &lonlat_pts,
        Some(&raw_coords),
        pq.resample,
        None,
    )
    .await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /mosaicjson/profile` and `POST /mosaic/{name}/profile`
pub(super) async fn handle_mosaic_catalog_profile(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let resample_explicit = pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let mut mx_min = f64::INFINITY;
            let mut my_min = f64::INFINITY;
            let mut mx_max = f64::NEG_INFINITY;
            let mut my_max = f64::NEG_INFINITY;
            for part in &norm_parts {
                for &(lon, lat) in part {
                    let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
                    if mx.is_finite() && my.is_finite() {
                        mx_min = mx_min.min(mx);
                        my_min = my_min.min(my);
                        mx_max = mx_max.max(mx);
                        my_max = my_max.max(my);
                    }
                }
            }
            let allow_flat_fallback = !catalog.supports_named_assets();
            let first_url = if mx_min.is_finite() {
                let q = catalog_query_from_pq(pq, [mx_min, my_min, mx_max, my_max], None);
                let candidates = catalog.query_scenes_3857_async(&q).await?;
                candidates
                    .into_iter()
                    .find_map(|s| s.resolve_hrefs(&pq.assets, allow_flat_fallback))
                    .and_then(|v| v.into_iter().next())
            } else {
                None
            };
            let first_url = first_url.ok_or_else(|| {
                EngineError::NotFound("profile transect is completely outside mosaic bounds".into())
            })?;
            let cog = engine
                .store
                .open_uri(&first_url)
                .await
                .map_err(|e| crate::engine::asset_fetch_error(&first_url, e))?;
            let crs = engine.get_or_build_crs(&cog)?;
            let ifd0 = cog.index.full_res();
            let p = discretize_native_profile(
                &norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            (p, None)
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };

    let matrix = sample_mosaic_matrix(
        engine,
        pq,
        catalog,
        &prof.lonlat_pts,
        None,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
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
    resample: ResampleMode,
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

/// Discretize Zarr profile query + body and optionally pick multiscale resolution via `avg_step_m`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_zarr_profile(
    raw_query: &str,
    parsed_resample: ResampleMode,
    resample_explicit: bool,
    coord_crs: Option<&CrsModel>,
    base_geo: &ZarrGeo,
    base_w: u32,
    base_h: u32,
    body_bytes: &[u8],
) -> Result<(DiscretizedProfile, ResampleMode, Option<f64>), EngineError> {
    let params = parse_profile_params(raw_query, parsed_resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = coord_crs.or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    match params.sampling {
        ProfileSampling::NativeGrid => {
            let prof = cogzilla_tiler::profile::discretize_native_profile_zarr(
                &norm_parts,
                is_multi,
                base_geo,
                base_w,
                base_h,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            Ok((prof, params.resample, None))
        }
        sampling => {
            let prof = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let ds_m = prof.avg_step_m();
            Ok((prof, params.resample, Some(ds_m)))
        }
    }
}

/// Complete Zarr profile sampling after `zarr::stats` resolves any multiscale array level.
#[allow(clippy::too_many_arguments)]
pub(super) async fn finish_zarr_profile(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    band_idx: Option<u64>,
    prof: &DiscretizedProfile,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f32>,
    expression: Option<&str>,
) -> Result<serde_json::Value, EngineError> {
    let cfg = crate::config::Config::global();
    let mat = sample_zarr_points(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        band_idx,
        &prof.lonlat_pts,
        resample,
        unscale,
        nodata,
        cfg.max_batch_blocks,
    )
    .await
    .map_err(super::zarr::zarr_err_to_engine_err)?;
    let mat = apply_batch_expression(mat, expression)?;
    build_profile_response_json(prof, &mat)
}
