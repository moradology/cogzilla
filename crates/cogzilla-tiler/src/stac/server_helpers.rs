//! Pure (wasm32-clean) STAC helpers for bounds combination, metadata JSON, point expression
//! stacking/evaluation, and statistics merging.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_zonal::{StatsOptions, compute_f32_band_stats};
use serde_json::{Map, Value, json};

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::stac::item::{
    EpochFootprintMode, StacItem, rewrite_stac_expr_to, rewrite_stac_expr_with,
};

pub fn wgs84_boxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

pub fn aspect_preserving_dims(bbox: [f64; 4], max_size: u32) -> (u32, u32) {
    let dx = (bbox[2] - bbox[0]).abs();
    let dy = (bbox[3] - bbox[1]).abs();
    let max_s = max_size.clamp(1, 4096) as f64;
    if dx <= 0.0 || dy <= 0.0 {
        return (max_size.clamp(1, 4096), max_size.clamp(1, 4096));
    }
    if dx >= dy {
        (max_s as u32, ((max_s * dy / dx).round() as u32).max(1))
    } else {
        (((max_s * dx / dy).round() as u32).max(1), max_s as u32)
    }
}

pub fn resolve_query_dims(
    def_w: u32,
    def_h: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
) -> (u32, u32) {
    let clamp = |v: u32| v.clamp(1, 4096);
    match (req_w, req_h) {
        (Some(w), Some(h)) => (clamp(w), clamp(h)),
        (Some(w), None) => {
            let w = clamp(w);
            let h = ((w as f64 * (def_h.max(1) as f64) / (def_w.max(1) as f64)).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, Some(h)) => {
            let h = clamp(h);
            let w = ((h as f64 * (def_w.max(1) as f64) / (def_h.max(1) as f64)).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, None) => (clamp(def_w), clamp(def_h)),
    }
}

pub fn reproject_wgs84_bounds(
    wgs: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
) -> Result<[f64; 4], TilerError> {
    if matches!(dst_crs, cogzilla_proj::CrsModel::Geographic) {
        return Ok(wgs);
    }
    let [w, s, e, n] = wgs;
    let steps = 8usize;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut sample = |lon: f64, lat: f64| {
        let (x, y) = dst_crs.from_lonlat_deg(lon, lat);
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    };
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        sample(w + t * (e - w), s);
        sample(w + t * (e - w), n);
        sample(w, s + t * (n - s));
        sample(e, s + t * (n - s));
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return Err(TilerError::BadRequest(
            "failed to reproject WGS84 bounds to target CRS".into(),
        ));
    }
    Ok([min_x, min_y, max_x, max_y])
}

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
        items
            .iter()
            .map(|it| it.id.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }
}

pub fn list_item_asset_keys(items: &[Arc<StacItem>]) -> Vec<String> {
    if items.len() <= 1 {
        items.first().map(|it| it.assets.keys().cloned().collect()).unwrap_or_default()
    } else {
        items
            .iter()
            .enumerate()
            .flat_map(|(idx, item)| {
                let e = idx + 1;
                item.assets.keys().map(move |k| format!("t{e}:{k}"))
            })
            .collect()
    }
}

pub fn combine_epoch_bboxes(
    per_epoch: &[[f64; 4]],
    mode: EpochFootprintMode,
) -> Result<[f64; 4], TilerError> {
    let mut acc = match mode {
        EpochFootprintMode::Intersection => [
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        ],
        EpochFootprintMode::Union => [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
    };
    for b in per_epoch {
        match mode {
            EpochFootprintMode::Intersection => {
                acc[0] = acc[0].max(b[0]);
                acc[1] = acc[1].max(b[1]);
                acc[2] = acc[2].min(b[2]);
                acc[3] = acc[3].min(b[3]);
            }
            EpochFootprintMode::Union => {
                acc[0] = acc[0].min(b[0]);
                acc[1] = acc[1].min(b[1]);
                acc[2] = acc[2].max(b[2]);
                acc[3] = acc[3].max(b[3]);
            }
        }
    }
    if !acc.iter().all(|v| v.is_finite()) || acc[0] >= acc[2] || acc[1] >= acc[3] {
        return Err(TilerError::NotFound(
            "multi-epoch STAC items have no spatial overlap".into(),
        ));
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

pub fn build_zarr_tilejson(
    item_id: &str,
    host: &str,
    stac_prefix: &str,
    tms: &str,
    raw_query: &str,
    minz: u8,
    maxz: u8,
    wgs: [f64; 4],
) -> Value {
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    json!({
        "tilejson": "3.0.0",
        "name": item_id,
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [format!("{origin}/{stac_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}")],
        "minzoom": minz,
        "maxzoom": maxz,
        "bounds": wgs,
        "center": [0.5 * (wgs[0] + wgs[2]), 0.5 * (wgs[1] + wgs[3]), minz],
    })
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
        let plane: Vec<f32> = raw[start..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let desc = if nb == 1 {
            alg_name.to_string()
        } else {
            format!("{alg_name}_b{}", b + 1)
        };
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_context(ctx, &plane, &desc, stats_opts),
        );
    }
    Value::Object(map)
}

pub fn empty_alg_stats_map(alg_name: &str, stats_opts: &StatsOptions) -> Value {
    let nb = lookup_algorithm(alg_name)
        .and_then(|d| d.out_bands)
        .unwrap_or(1) as usize;
    let mut map = Map::new();
    for b in 0..nb {
        let desc = if nb == 1 {
            alg_name.to_string()
        } else {
            format!("{alg_name}_b{}", b + 1)
        };
        let mut empty = compute_f32_band_stats(&[], &desc, stats_opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        map.insert(format!("b{}", b + 1), empty);
    }
    Value::Object(map)
}

pub fn empty_expr_stats_map(
    compiled: &[(String, ExprProgram)],
    stats_opts: &StatsOptions,
) -> Value {
    let mut map = Map::new();
    for (idx, (desc, _)) in compiled.iter().enumerate() {
        let mut empty = compute_f32_band_stats(&[], desc, stats_opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        map.insert(format!("b{}", idx + 1), empty);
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
                None if !fallback_bidx.is_empty() => {
                    fallback_bidx.iter().map(|&b| b as usize).collect()
                }
                None => (1..=nb).collect(),
            }
        };
        for i in bands_iter {
            if let Some(v) = obj.get(&format!("b{i}")) {
                let mut band_val = v.clone();
                if let Some(bobj) = band_val.as_object_mut() {
                    let desc = if asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{i}")
                    };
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

pub fn compile_expr_or_preset(
    text: &str,
    max_ops: usize,
    bidx: &[u16],
) -> Result<ExprProgram, TilerError> {
    if let Some(preset) = cogzilla_kernel::SpectralExpr::from_str_opt(text.trim())
        && let Some(ops) = preset.to_ops()
    {
        let n = preset.required_bands();
        let used_bands = if bidx.len() >= n {
            bidx[..n].to_vec()
        } else {
            (1..=n as u16).collect()
        };
        return Ok(ExprProgram::from_pointwise_ops(ops.to_vec(), used_bands, 8));
    }
    ExprProgram::compile_with_limit(text, max_ops).map_err(TilerError::BadRequest)
}

pub fn expression_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|p| !p.is_empty())
}

pub fn substitute_band_tokens(expr: &str, mut to: impl FnMut(usize) -> Option<String>) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            let replaced = ident
                .strip_prefix(['b', 'B'])
                .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse().ok())
                .and_then(&mut to);
            out.push_str(replaced.as_deref().unwrap_or(ident));
        } else {
            let ch = expr[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub fn names_in_expression(expr: &str, names: &[String]) -> bool {
    let found = std::cell::Cell::new(false);
    let _ = rewrite_stac_expr_to(expr, names, |asset, _, _| {
        found.set(true);
        Ok(asset)
    });
    found.get()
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
    let names: Vec<Value> = pt
        .get("band_names")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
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
            if prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
            let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                if b == 0 || (b as usize) > n_bands {
                    return Err(TilerError::BadRequest(format!(
                        "expression references b{b} but point query only has {n_bands} bands"
                    )));
                }
                slot_vals.push(
                    vals[(b - 1) as usize]
                        .as_f64()
                        .map(|x| x as f32)
                        .unwrap_or(f32::NAN),
                );
            }
            let res = prog.eval(&slot_vals);
            out_vals.push(if res.is_finite() { json!(res) } else { Value::Null });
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
        let mut f_vals = Vec::with_capacity(bidx.len());
        let mut f_names = Vec::with_capacity(bidx.len());
        let mut f_descs = Vec::with_capacity(bidx.len());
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
                    if prog.halo_pixels() > 0 {
                        return Err(TilerError::BadRequest(format!(
                            "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                            prog.first_spatial_op_name().unwrap_or("focal")
                        )));
                    }
                    let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
                    for &b in &prog.used_bands {
                        if b == 0 || (b as usize) > vs.len() {
                            return Err(TilerError::BadRequest(format!(
                                "expression references b{b} out of range for asset '{name}' (dataset has {} bands)",
                                vs.len()
                            )));
                        }
                        slot_vals.push(
                            vs[(b - 1) as usize]
                                .as_f64()
                                .map(|v| v as f32)
                                .unwrap_or(f32::NAN),
                        );
                    }
                    let r = prog.eval(&slot_vals);
                    all_vals.push(if r.is_finite() { json!(r) } else { Value::Null });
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
                    all_names.push(if asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{b}")
                    });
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
                    all_names.push(if asset_as_band {
                        name.clone()
                    } else {
                        format!("{name}_b{}", i + 1)
                    });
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
            let offsets: Vec<usize> = stacked
                .iter()
                .map(|bands| {
                    let first = at;
                    at += bands.len();
                    first
                })
                .collect();
            Some(rewrite_stac_expr_to(expr, &asset_names, |asset, name, band| {
                let place = match band {
                    None => Some(0),
                    Some(k) => stacked[asset - 1].iter().position(|&b| usize::from(b) == k),
                };
                place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "band {} of asset '{name}' is not read",
                        band.unwrap_or(0)
                    ))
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
                        asset_names[0],
                        sel.len()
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
    let describe = if single_pick.is_some() {
        rewritten_expr.as_deref()
    } else {
        expr_raw
    };
    if let Some(request) = describe {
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
        let vs_opt = pt_opt
            .as_ref()
            .and_then(|p| p.get("values"))
            .and_then(|v| v.as_array());
        let nb = band_counts[idx].max(1);
        let picked: Vec<u16> = match explicit_bidx {
            Some(b) => b.clone(),
            None if asset_as_band => vec![1],
            None => (1..=nb as u16).collect(),
        };
        for b in picked {
            let val = vs_opt
                .and_then(|vs| vs.get((b - 1) as usize))
                .cloned()
                .unwrap_or(Value::Null);
            all_vals.push(val);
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
                json!(substitute_band_tokens(part, |k| {
                    slot_descriptions.get(k.wrapping_sub(1)).cloned()
                }))
            })
            .collect();
        pt_json["band_descriptions"] = Value::Array(described);
    }
    Ok(pt_json)
}
