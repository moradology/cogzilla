//! Pure (wasm32-clean) STAC helpers for bounds combination, metadata JSON, point expression
//! stacking/evaluation, and statistics merging.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_zonal::StatsOptions;
use serde_json::{Map, Value, json};

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::stac::item::{
    EpochFootprintMode, StacItem, rewrite_stac_expr_to, rewrite_stac_expr_with,
};
use crate::stac::multi_asset::le_bytes_to_f32_vec;


pub use crate::geo::{
    reproject_wgs84_bounds, wgs84_bboxes_intersect as wgs84_boxes_intersect,
};
pub use crate::plan::dims::{aspect_preserving_dims, resolve_query_dims};

pub fn bounds_polygon(b: [f64; 4]) -> Value {
    json!({
        "type": "Polygon",
        "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]
    })
}

pub fn combined_item_id(items: &[Arc<StacItem>]) -> String {
    if items.len() == 1 {
        items[0].id.clone()
    } else {
        items.iter().map(|it| it.id.as_str()).collect::<Vec<_>>().join("+")
    }
}

pub fn list_item_asset_keys(items: &[Arc<StacItem>]) -> Vec<String> {
    if items.len() <= 1 {
        items.first().map(|it| it.assets.keys().cloned().collect()).unwrap_or_default()
    } else {
        items
            .iter()
            .enumerate()
            .flat_map(|(idx, item)| item.assets.keys().map(move |k| format!("t{}:{k}", idx + 1)))
            .collect()
    }
}

pub fn combine_epoch_bboxes(
    per_epoch: &[[f64; 4]],
    mode: EpochFootprintMode,
) -> Result<[f64; 4], TilerError> {
    let mut acc = match mode {
        EpochFootprintMode::Intersection => [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY],
        EpochFootprintMode::Union => [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
    };
    for b in per_epoch {
        acc = match mode {
            EpochFootprintMode::Intersection => [acc[0].max(b[0]), acc[1].max(b[1]), acc[2].min(b[2]), acc[3].min(b[3])],
            EpochFootprintMode::Union => [acc[0].min(b[0]), acc[1].min(b[1]), acc[2].max(b[2]), acc[3].max(b[3])],
        };
    }
    if !acc.iter().all(|v| v.is_finite()) || acc[0] >= acc[2] || acc[1] >= acc[3] {
        return Err(TilerError::NotFound("multi-epoch STAC items have no spatial overlap".into()));
    }
    Ok(acc)
}

pub fn check_epoch_bounds_overlap(
    asset_bounds: &[Option<[f64; 4]>],
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    footprint_mode: EpochFootprintMode,
    query_wgs: [f64; 4],
) -> Result<(), TilerError> {
    let mut epoch_hit = vec![false; referenced_epochs.len()];
    for (idx, b_opt) in asset_bounds.iter().enumerate() {
        let ep = slot_epochs.get(idx).copied().unwrap_or(1);
        let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) else {
            continue;
        };
        if !epoch_hit[pos]
            && let Some(b) = *b_opt
            && wgs84_boxes_intersect(b, query_wgs)
        {
            epoch_hit[pos] = true;
        }
    }
    let ok = match footprint_mode {
        EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        EpochFootprintMode::Union => epoch_hit.iter().any(|&h| h),
    };
    if !ok {
        return Err(TilerError::NotFound(
            "query bounds are outside multi-epoch STAC overlap".into(),
        ));
    }
    Ok(())
}

pub fn check_stats_algorithm(
    alg: Option<&str>,
    include_pansharpen: bool,
) -> Result<(bool, bool), TilerError> {
    let dem_def = alg.and_then(lookup_algorithm);
    if let Some(def) = dem_def
        && def.is_visual_only()
    {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{}' produces visual colorized RGB and is not supported on /statistics",
            def.name
        )));
    }
    let is_dem_alg = dem_def.is_some_and(|d| {
        d.kind == AlgorithmKind::Dem
            || matches!(d.id, AlgorithmId::LuptonRgb | AlgorithmId::Pansharpen)
    });
    let is_spatial_alg = dem_def.is_some_and(|d| {
        matches!(d.kind, AlgorithmKind::Dem | AlgorithmKind::Windowed)
            || d.id == AlgorithmId::LuptonRgb
            || (include_pansharpen && d.id == AlgorithmId::Pansharpen)
    });
    Ok((is_dem_alg, is_spatial_alg))
}

pub fn raw_f32_planes_to_stats_map<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    raw: &Bytes,
    n_px: usize,
    alg_name: &str,
    stats_opts: &StatsOptions,
) -> Value {
    let nb = if n_px > 0 && raw.len() >= n_px * 4 {
        (raw.len() / (n_px * 4)).clamp(1, 16)
    } else {
        1
    };
    let mut map = Map::new();
    for b in 0..nb {
        let start = b * n_px * 4;
        let end = (start + n_px * 4).min(raw.len());
        let plane = le_bytes_to_f32_vec(&raw[start..end], (end - start) / 4);
        let desc = if nb == 1 { alg_name.to_string() } else { format!("{alg_name}_b{}", b + 1) };
        map.insert(format!("b{}", b + 1), compute_f32_band_stats_with_context(ctx, &plane, &desc, stats_opts));
    }
    Value::Object(map)
}

fn empty_band_stats_entry(desc: &str, stats_opts: &StatsOptions) -> Value {
    crate::zonal_native::empty_band_stats_json(desc, None, stats_opts)
}

pub fn empty_alg_stats_map(alg_name: &str, stats_opts: &StatsOptions) -> Value {
    let nb = lookup_algorithm(alg_name).and_then(|d| d.out_bands).unwrap_or(1) as usize;
    let mut map = Map::new();
    for b in 0..nb {
        let desc = if nb == 1 { alg_name.to_string() } else { format!("{alg_name}_b{}", b + 1) };
        map.insert(format!("b{}", b + 1), empty_band_stats_entry(&desc, stats_opts));
    }
    Value::Object(map)
}

pub fn empty_expr_stats_map(
    compiled: &[(String, ExprProgram)],
    stats_opts: &StatsOptions,
) -> Value {
    let mut map = Map::new();
    for (idx, (desc, _)) in compiled.iter().enumerate() {
        map.insert(format!("b{}", idx + 1), empty_band_stats_entry(desc, stats_opts));
    }
    Value::Object(map)
}

pub fn merge_per_asset_stats(
    names: &[String],
    ordered: Vec<Option<(usize, Value)>>,
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    asset_as_band: bool,
    fallback_bidx: &[u16],
) -> Value {
    let mut map = Map::new();
    let mut band_idx = 1usize;
    for ((name, slot), (own, sel)) in names.iter().zip(ordered).zip(entry_opts) {
        let Some((nb, st)) = slot else { continue };
        let Some(obj) = st.as_object() else { continue };
        let bands_iter: Vec<usize> = if own.is_some() {
            vec![1]
        } else {
            match sel.as_deref() {
                Some(sel) => sel.iter().map(|&b| b as usize).collect(),
                None if asset_as_band => vec![1],
                None if !fallback_bidx.is_empty() => fallback_bidx.iter().map(|&b| b as usize).collect(),
                None => (1..=nb).collect(),
            }
        };
        for i in bands_iter {
            if let Some(v) = obj.get(&format!("b{i}")) {
                let mut band_val = v.clone();
                if let Some(bobj) = band_val.as_object_mut() {
                    let desc = if asset_as_band { name.clone() } else { format!("{name}_b{i}") };
                    bobj.insert("description".to_string(), json!(desc));
                }
                map.insert(format!("b{band_idx}"), band_val);
                band_idx += 1;
            }
        }
    }
    Value::Object(map)
}

pub fn filter_asset_stats_bands(st: Value, sel: &[u16]) -> Value {
    if let Some(obj) = st.as_object() {
        let mut filtered = Map::new();
        for &b in sel {
            let k = format!("b{b}");
            if let Some(v) = obj.get(&k) {
                filtered.insert(k, v.clone());
            }
        }
        Value::Object(filtered)
    } else {
        st
    }
}

pub use crate::algorithm_math::{
    compile_expr_or_preset, expression_parts, substitute_band_tokens,
};

pub fn names_in_expression(expr: &str, names: &[String]) -> bool {
    let found = std::cell::Cell::new(false);
    let _ = rewrite_stac_expr_to(expr, names, |asset, _, _| {
        found.set(true);
        Ok(asset)
    });
    found.get()
}

fn eval_point_expr_prog(
    prog: &ExprProgram,
    vs: &[Value],
    out_of_range_msg: impl FnOnce(u16) -> String,
) -> Result<Value, TilerError> {
    if prog.halo_pixels() > 0 {
        return Err(TilerError::BadRequest(format!(
            "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
            prog.first_spatial_op_name().unwrap_or("focal")
        )));
    }
    let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
    for &b in &prog.used_bands {
        if b == 0 || (b as usize) > vs.len() {
            return Err(TilerError::BadRequest(out_of_range_msg(b)));
        }
        slot_vals.push(vs[(b - 1) as usize].as_f64().map_or(f32::NAN, |v| v as f32));
    }
    let r = prog.eval(&slot_vals);
    Ok(if r.is_finite() { json!(r) } else { Value::Null })
}

/// Apply `?expression=` or `?bidx=` filtering to a point JSON object (`values`, `band_names`,
/// `band_descriptions`).
pub fn apply_point_filters(
    pt: &mut Value,
    expr_raw: Option<&str>,
    bidx: &[u16],
) -> Result<(), TilerError> {
    let Some(vals) = pt.get("values").and_then(|v| v.as_array()).cloned() else {
        return Ok(());
    };
    let names: Vec<Value> = pt.get("band_names").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let descs: Vec<Value> = pt
        .get("band_descriptions")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_else(|| names.clone());

    if let Some(raw_expr) = expr_raw {
        let parts: Vec<&str> = expression_parts(raw_expr).collect();
        if parts.is_empty() {
            return Err(TilerError::BadRequest("empty expression".into()));
        }
        if parts.len() > 16 {
            return Err(TilerError::BadRequest(
                "expression exceeds max 16 semicolon-separated outputs".into(),
            ));
        }
        let n_bands = vals.len();
        let mut out_vals = Vec::with_capacity(parts.len());
        let mut out_names = Vec::with_capacity(parts.len());
        for expr in parts {
            let prog = compile_expr_or_preset(expr, ExprProgram::MAX_OPS, &[])?;
            out_vals.push(eval_point_expr_prog(&prog, &vals, |b| {
                format!("expression references b{b} but point query only has {n_bands} bands")
            })?);
            out_names.push(json!(expr));
        }
        let band_names: Vec<Value> = (1..=out_vals.len()).map(|i| json!(format!("b{i}"))).collect();
        pt["values"] = Value::Array(out_vals);
        pt["band_names"] = Value::Array(band_names);
        pt["band_descriptions"] = Value::Array(out_names);
        return Ok(());
    }

    if !bidx.is_empty() {
        let n_bands = vals.len();
        let (mut f_vals, mut f_names, mut f_descs) =
            (Vec::with_capacity(bidx.len()), Vec::with_capacity(bidx.len()), Vec::with_capacity(bidx.len()));
        for &b in bidx {
            if b == 0 || (b as usize) > n_bands {
                return Err(TilerError::BadRequest(format!(
                    "bidx {b} out of range (dataset has {n_bands} bands)"
                )));
            }
            let i = (b - 1) as usize;
            f_vals.push(vals[i].clone());
            f_names.push(names.get(i).cloned().unwrap_or_else(|| json!(format!("b{b}"))));
            f_descs.push(descs.get(i).cloned().unwrap_or_else(|| json!(format!("b{b}"))));
        }
        pt["values"] = Value::Array(f_vals);
        pt["band_names"] = Value::Array(f_names);
        pt["band_descriptions"] = Value::Array(f_descs);
    }
    Ok(())
}

/// Assemble and evaluate a single-item STAC `/stac/point/{lon},{lat}` response from sampled
/// per-asset point JSON values.
#[allow(clippy::too_many_arguments)]
pub fn assemble_single_epoch_stac_point(
    names: Vec<String>,
    ordered: Vec<Option<Value>>,
    entry_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
    stac_prefix: &str,
    expr_raw: Option<&str>,
    rewritten_expr: Option<String>,
    asset_as_band: bool,
    bidx: &[u16],
    (x, y): (f64, f64),
) -> Result<Value, TilerError> {
    let mut all_vals = Vec::new();
    let mut all_names = Vec::new();
    let single_pick: Option<Vec<u16>> = match entry_opts.as_slice() {
        [(None, Some(sel))] if rewritten_expr.is_some() => Some(sel.clone()),
        _ => None,
    };
    let single_asset_expr = names.len() == 1
        && rewritten_expr.is_some()
        && (single_pick.is_some()
            || entry_opts.iter().all(|(own, sel)| own.is_none() && sel.is_none()));
    let mut used_asset_bidx = false;
    let named = stac_prefix == "stac"
        && names.len() > 1
        && expr_raw.is_some_and(|expr| names_in_expression(expr, &names));
    if named && entry_opts.iter().any(|(own, _)| own.is_some()) {
        return Err(TilerError::BadRequest(
            "an expression over the results of the assets' own band math takes b1..bn, not asset names"
                .into(),
        ));
    }
    let asset_names = names.clone();
    let mut stacked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, pt), (own, sel)) in names.into_iter().zip(ordered).zip(entry_opts) {
        let mut on_stack: Vec<u16> = Vec::new();
        if let Some(vs) = pt.as_ref().and_then(|p| p["values"].as_array()) {
            if asset_as_band {
                let gives = match (own.as_deref(), sel.as_deref()) {
                    (Some(own), _) => expression_parts(own).count(),
                    (None, Some(sel)) => sel.len(),
                    (None, None) => vs.len(),
                };
                if gives > 1 {
                    return Err(TilerError::BadRequest(format!(
                        "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
                    )));
                }
            }
            if !single_asset_expr
                && let Some(expr_str) = own.as_deref()
            {
                for expr in expression_parts(expr_str) {
                    let prog = ExprProgram::compile(expr).map_err(TilerError::BadRequest)?;
                    let val = eval_point_expr_prog(&prog, vs, |b| {
                        format!("expression references b{b} out of range for asset '{name}' (dataset has {} bands)", vs.len())
                    })?;
                    all_vals.push(val);
                    all_names.push(format!("{name}_{expr}"));
                    on_stack.push(0);
                }
            } else if !single_asset_expr
                && let Some(sel) = sel.as_deref()
            {
                used_asset_bidx = true;
                let iter_sel = if asset_as_band { &sel[..sel.len().min(1)] } else { sel };
                for &b in iter_sel {
                    if b == 0 || (b as usize) > vs.len() {
                        return Err(TilerError::BadRequest(format!(
                            "band {b} out of range for asset '{name}' (dataset has {} bands)",
                            vs.len()
                        )));
                    }
                    all_vals.push(vs[(b as usize) - 1].clone());
                    all_names.push(if asset_as_band { name.clone() } else { format!("{name}_b{b}") });
                    on_stack.push(b);
                }
            } else if asset_as_band && single_pick.is_none() {
                if let Some(v) = vs.first() {
                    all_vals.push(v.clone());
                    all_names.push(name.clone());
                    on_stack.push(1);
                }
            } else {
                for (i, v) in vs.iter().enumerate() {
                    all_vals.push(v.clone());
                    all_names.push(if asset_as_band { name.clone() } else { format!("{name}_b{}", i + 1) });
                    on_stack.push((i + 1) as u16);
                }
            }
        }
        stacked.push(on_stack);
    }
    let stack_names = all_names.clone();
    let rewritten_expr = match expr_raw {
        Some(expr) if named => {
            let mut at = 0usize;
            let offsets: Vec<usize> = stacked.iter().map(|b| { let f = at; at += b.len(); f }).collect();
            Some(rewrite_stac_expr_to(expr, &asset_names, |asset, name, band| {
                let place = match band {
                    None => Some(0),
                    Some(k) => stacked[asset - 1].iter().position(|&b| usize::from(b) == k),
                };
                place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
                    TilerError::BadRequest(format!("band {} of asset '{name}' is not read", band.unwrap_or(0)))
                })
            })?)
        }
        Some(expr) if single_pick.is_some() => {
            let sel = single_pick.as_deref().unwrap_or_default();
            let read: &[String] = if stac_prefix == "stac" { &asset_names } else { &[] };
            Some(rewrite_stac_expr_with(
                expr,
                read,
                |_, _, band| Ok(band.unwrap_or_else(|| sel.first().map_or(1, |&b| usize::from(b)))),
                |k| match sel.get(k.wrapping_sub(1)) {
                    Some(&b) => Ok(Some(usize::from(b))),
                    None => Err(TilerError::BadRequest(format!(
                        "band {k} out of range for asset '{}' ({} bands chosen)",
                        asset_names[0], sel.len()
                    ))),
                },
            )?)
        }
        _ => rewritten_expr,
    };
    let band_names: Vec<String> = (1..=all_vals.len()).map(|i| format!("b{i}")).collect();
    let mut pt_json = json!({
        "coordinates": [x, y],
        "values": all_vals,
        "band_names": band_names,
        "band_descriptions": all_names,
    });
    let point_bidx: &[u16] = if used_asset_bidx && rewritten_expr.is_none() { &[] } else { bidx };
    apply_point_filters(&mut pt_json, rewritten_expr.as_deref(), point_bidx)?;
    if let Some(request) = if single_pick.is_some() { rewritten_expr.as_deref() } else { expr_raw } {
        let described: Vec<Value> = expression_parts(request)
            .map(|part| {
                json!(substitute_band_tokens(part, |k| {
                    let token = format!("b{k}");
                    if single_pick.is_none() && stac_prefix == "stac" && asset_names.contains(&token) {
                        return None;
                    }
                    stack_names.get(k.wrapping_sub(1)).cloned()
                }))
            })
            .collect();
        pt_json["band_descriptions"] = Value::Array(described);
    }
    Ok(pt_json)
}

/// Assemble and evaluate a multi-epoch STAC `/stac/point/{lon},{lat}` response.
#[allow(clippy::too_many_arguments)]
pub fn assemble_multi_epoch_stac_point(
    explicit_bidxs: &[Option<Vec<u16>>],
    band_counts: &[usize],
    ordered: Vec<Option<Value>>,
    slot_descriptions: &[String],
    rewritten_expr: Option<&str>,
    asset_as_band: bool,
    point_bidx: &[u16],
    (x, y): (f64, f64),
) -> Result<Value, TilerError> {
    let mut all_vals = Vec::with_capacity(slot_descriptions.len());
    for (idx, (explicit_bidx, pt_opt)) in explicit_bidxs.iter().zip(ordered).enumerate() {
        let vs_opt = pt_opt.as_ref().and_then(|p| p.get("values")).and_then(|v| v.as_array());
        let nb = band_counts[idx].max(1);
        let picked: Vec<u16> = match explicit_bidx {
            Some(b) => b.clone(),
            None if asset_as_band => vec![1],
            None => (1..=nb as u16).collect(),
        };
        for b in picked {
            all_vals.push(
                vs_opt.and_then(|vs| vs.get((b - 1) as usize)).cloned().unwrap_or(Value::Null),
            );
        }
    }
    let band_names: Vec<String> = (1..=all_vals.len()).map(|i| format!("b{i}")).collect();
    let mut pt_json = json!({
        "coordinates": [x, y],
        "values": all_vals,
        "band_names": band_names,
        "band_descriptions": slot_descriptions,
    });
    apply_point_filters(&mut pt_json, rewritten_expr, point_bidx)?;
    if let Some(rw) = rewritten_expr {
        let described: Vec<Value> = expression_parts(rw)
            .map(|part| {
                json!(substitute_band_tokens(part, |k| slot_descriptions.get(k.wrapping_sub(1)).cloned()))
            })
            .collect();
        pt_json["band_descriptions"] = Value::Array(described);
    }
    Ok(pt_json)
}

#[cfg(test)]
mod tests {
    use cogzilla_proj::CrsModel;

    use super::{reproject_wgs84_bounds, resolve_query_dims};
    use crate::error::TilerError;

    #[test]
    fn reproject_wgs84_bounds_geographic_and_epsg3857() {
        let wgs = [-122.5, 37.5, -122.0, 38.0];
        assert_eq!(reproject_wgs84_bounds(wgs, &CrsModel::Geographic).unwrap(), wgs);

        let merc = reproject_wgs84_bounds(wgs, &CrsModel::Epsg3857).unwrap();
        let (x0, y0) = CrsModel::Epsg3857.from_lonlat_deg(wgs[0], wgs[1]);
        let (x1, y1) = CrsModel::Epsg3857.from_lonlat_deg(wgs[2], wgs[3]);
        assert!((merc[0] - x0).abs() < 1e-6);
        assert!((merc[1] - y0).abs() < 1e-6);
        assert!((merc[2] - x1).abs() < 1e-6);
        assert!((merc[3] - y1).abs() < 1e-6);
        assert_eq!(merc, crate::geo::reproject_wgs84_bounds(wgs, &CrsModel::Epsg3857).unwrap());

        // Global bounds in Web Mercator clamp polar latitudes to WEB_MERCATOR_MAX_LAT.
        let global = reproject_wgs84_bounds([-180.0, -90.0, 180.0, 90.0], &CrsModel::Epsg3857)
            .unwrap();
        let limit = cogzilla_proj::ORIGIN_SHIFT;
        assert!((global[0] + limit).abs() < 1e-3);
        assert!((global[1] + limit).abs() < 1e-3);
        assert!((global[2] - limit).abs() < 1e-3);
        assert!((global[3] - limit).abs() < 1e-3);
    }

    #[test]
    fn reproject_wgs84_bounds_utm_and_antimeridian() {
        let utm18n = CrsModel::from_epsg(32618).unwrap();
        let wgs = [-75.5, 40.0, -74.5, 41.0];
        let proj = reproject_wgs84_bounds(wgs, &utm18n).unwrap();
        assert_eq!(proj, crate::geo::reproject_wgs84_bounds(wgs, &utm18n).unwrap());
        let (cx, cy) = utm18n.from_lonlat_deg(-75.0, 40.5);
        assert!(cx > proj[0] && cx < proj[2] && cy > proj[1] && cy < proj[3]);

        // Antimeridian-crossing Fiji bounds in UTM 01S stay compact (< 1000 km wide).
        let utm01s = CrsModel::from_epsg(32701).unwrap();
        let fiji = reproject_wgs84_bounds([177.0, -20.0, -178.0, -16.0], &utm01s).unwrap();
        let (fx, fy) = utm01s.from_lonlat_deg(179.5, -18.0);
        assert!(fx >= fiji[0] && fx <= fiji[2] && fy >= fiji[1] && fy <= fiji[3]);
        assert!((fiji[2] - fiji[0]) < 1_000_000.0);
    }

    #[test]
    fn reproject_wgs84_bounds_polar_clamping_and_invalid_bounds() {
        let utm31n = CrsModel::from_epsg(32631).unwrap();
        // Global WGS84 bounds clamp to ±89.35° for TransverseMercator and succeed.
        let global_utm = reproject_wgs84_bounds([-180.0, -90.0, 180.0, 90.0], &utm31n).unwrap();
        assert!(global_utm.iter().all(|v| v.is_finite()));
        assert!(global_utm[0] < global_utm[2] && global_utm[1] < global_utm[3]);

        // Strictly polar bands collapse after ±89.35° clamping and return BadRequest.
        assert!(matches!(
            reproject_wgs84_bounds([0.0, 89.5, 10.0, 90.0], &utm31n),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            reproject_wgs84_bounds([0.0, -90.0, 10.0, -89.5], &utm31n),
            Err(TilerError::BadRequest(_))
        ));

        // Non-finite and degenerate bounds return BadRequest for projected CRSes.
        for bad in [
            [f64::NAN, 0.0, 10.0, 10.0],
            [0.0, f64::NEG_INFINITY, 10.0, 10.0],
            [10.0, 20.0, 10.0, 30.0],
            [10.0, 20.0, 20.0, 20.0],
        ] {
            assert!(
                matches!(
                    reproject_wgs84_bounds(bad, &CrsModel::Epsg3857),
                    Err(TilerError::BadRequest(_))
                ),
                "expected BadRequest for {bad:?}"
            );
        }
    }

    #[test]
    fn resolve_query_dims_matches_plan_dims() {
        for (dw, dh, rw, rh) in [
            (512, 256, None, None),
            (512, 256, Some(1024), None),
            (512, 256, None, Some(128)),
            (512, 256, Some(300), Some(400)),
            (8000, 4000, None, None),
        ] {
            assert_eq!(
                resolve_query_dims(dw, dh, rw, rh),
                crate::plan::dims::resolve_query_dims(dw, dh, rw, rh),
            );
        }
    }
}
