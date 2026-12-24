//! Pure (wasm32-clean) STAC helpers for bounds combination, metadata JSON, point expression
//! stacking/evaluation, and statistics merging.

use std::sync::Arc;

use crate::ExprProgram;
#[cfg(feature = "zonal")]
use cogzilla_zonal::StatsOptions;
use serde_json::{Map, Value, json};

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::error::TilerError;
use crate::output::select::DefaultBands;
use crate::point_batch::PointBands;
use crate::stac::item::{
    EpochFootprintMode, StacItem, rewrite_stac_expr_to, rewrite_stac_expr_with,
    stacked_band_offsets,
};

pub use crate::geo::{reproject_wgs84_bounds, wgs84_bboxes_intersect as wgs84_boxes_intersect};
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
        items
            .iter()
            .map(|it| it.id.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }
}

pub fn list_item_asset_keys(items: &[Arc<StacItem>]) -> Vec<String> {
    if items.len() <= 1 {
        items
            .first()
            .map(|it| it.assets.keys().cloned().collect())
            .unwrap_or_default()
    } else {
        items
            .iter()
            .enumerate()
            .flat_map(|(idx, item)| item.assets.keys().map(move |k| format!("t{}:{k}", idx + 1)))
            .collect()
    }
}

/// Combine every box in `all`; `None` when there are none or the result is not finite.
pub(crate) fn combine_all_bounds(
    all: impl IntoIterator<Item = [f64; 4]>,
    mode: EpochFootprintMode,
) -> Option<[f64; 4]> {
    all.into_iter()
        .reduce(|a, b| super::reader::combine_bounds(mode, a, b))
        .filter(|b| b.iter().all(|v| v.is_finite()))
}

pub fn combine_epoch_bboxes(
    per_epoch: &[[f64; 4]],
    mode: EpochFootprintMode,
) -> Result<[f64; 4], TilerError> {
    combine_all_bounds(per_epoch.iter().copied(), mode)
        .filter(|b| b[0] < b[2] && b[1] < b[3])
        .ok_or_else(|| {
            TilerError::OutOfBounds("multi-epoch STAC items have no spatial overlap".into())
        })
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
        return Err(TilerError::OutOfBounds(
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

#[cfg(feature = "zonal")]
pub use crate::band_stats::raw_f32_planes_to_stats_map;

#[cfg(feature = "zonal")]
fn empty_band_stats_entry(desc: &str, stats_opts: &StatsOptions) -> Value {
    crate::zonal_native::empty_band_stats_json(desc, None, stats_opts)
}

#[cfg(feature = "zonal")]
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
        map.insert(
            format!("b{}", b + 1),
            empty_band_stats_entry(&desc, stats_opts),
        );
    }
    Value::Object(map)
}

#[cfg(feature = "zonal")]
pub fn empty_expr_stats_map(
    compiled: &[(String, ExprProgram)],
    stats_opts: &StatsOptions,
) -> Value {
    let mut map = Map::new();
    for (idx, (desc, _)) in compiled.iter().enumerate() {
        map.insert(
            format!("b{}", idx + 1),
            empty_band_stats_entry(desc, stats_opts),
        );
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

pub use crate::algorithm_math::{compile_expr_or_preset, expression_parts, substitute_band_tokens};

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
    inputs_valid: &mut bool,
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
    *inputs_valid &= slot_vals.iter().all(|v| v.is_finite());
    let r = prog.eval(&slot_vals);
    Ok(if r.is_finite() { json!(r) } else { Value::Null })
}

/// Apply `?expression=` or `?bidx=` filtering to a point JSON object (`values`, `band_names`,
/// `band_descriptions`) whose values are all data bands. Named presets read the first of `bidx`,
/// or of the values when it is empty.
pub fn apply_point_filters(
    pt: &mut Value,
    expr_raw: Option<&str>,
    bidx: &[u16],
) -> Result<(), TilerError> {
    let count = pt["values"].as_array().map_or(0, Vec::len) as u16;
    apply_source_point_filters(pt, expr_raw, bidx, count.into())
}

/// [`apply_point_filters`] over the values of every source band, alpha included. A named preset
/// reads `data_bands` when `bidx` is empty; `bidx` and `bN` read any band.
pub fn apply_source_point_filters(
    pt: &mut Value,
    expr_raw: Option<&str>,
    bidx: &[u16],
    data_bands: DefaultBands,
) -> Result<(), TilerError> {
    filter_point_bands(pt, expr_raw, bidx, bidx, data_bands)
}

/// [`apply_source_point_filters`] with separate `bidx` for named presets.
fn filter_point_bands(
    pt: &mut Value,
    expr_raw: Option<&str>,
    bidx: &[u16],
    preset_bidx: &[u16],
    data_bands: DefaultBands,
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
        let mut inputs_valid = true;
        for expr in parts {
            let prog = compile_expr_or_preset(expr, ExprProgram::MAX_OPS, preset_bidx, data_bands)?;
            out_vals.push(eval_point_expr_prog(
                &prog,
                &vals,
                &mut inputs_valid,
                |b| format!("expression references b{b} but point query only has {n_bands} bands"),
            )?);
            out_names.push(json!(expr));
        }
        if out_vals.len() > 1 && !inputs_valid {
            out_vals.fill(Value::Null);
        }
        let band_names: Vec<Value> = (1..=out_vals.len())
            .map(|i| json!(format!("b{i}")))
            .collect();
        pt["values"] = Value::Array(out_vals);
        pt["band_names"] = Value::Array(band_names);
        pt["band_descriptions"] = Value::Array(out_names);
        return Ok(());
    }

    if !bidx.is_empty() {
        let n_bands = vals.len();
        let (mut f_vals, mut f_names, mut f_descs) = (
            Vec::with_capacity(bidx.len()),
            Vec::with_capacity(bidx.len()),
            Vec::with_capacity(bidx.len()),
        );
        for &b in bidx {
            if b == 0 || (b as usize) > n_bands {
                return Err(TilerError::band_out_of_range(usize::from(b), n_bands));
            }
            let i = (b - 1) as usize;
            f_vals.push(vals[i].clone());
            f_names.push(
                names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| json!(format!("b{b}"))),
            );
            f_descs.push(
                descs
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| json!(format!("b{b}"))),
            );
        }
        pt["values"] = Value::Array(f_vals);
        pt["band_names"] = Value::Array(f_names);
        pt["band_descriptions"] = Value::Array(f_descs);
    }
    Ok(())
}

/// Route family and URL prefix for single-item STAC operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StacRouteMode<'a> {
    Stac,
    PgstacItem(&'a str),
}

impl<'a> StacRouteMode<'a> {
    pub fn from_prefix(prefix: &'a str) -> Self {
        match prefix {
            "stac" => Self::Stac,
            prefix => Self::PgstacItem(prefix),
        }
    }

    pub fn as_prefix(self) -> &'a str {
        match self {
            Self::Stac => "stac",
            Self::PgstacItem(prefix) => prefix,
        }
    }

    pub fn is_pgstac_item(self) -> bool {
        matches!(self, Self::PgstacItem(_))
    }
}

/// Pre-validated stacking & expression-rewriting mode shared by single-point (`/stac/point`) and
/// multi-point (`/stac/points`, `/stac/profile`) STAC samplers.
pub(crate) enum PointStackMode {
    SingleAsset { pick: Option<Vec<u16>> },
    Named,
    Positional,
}

impl PointStackMode {
    pub(crate) fn is_single_asset(&self) -> bool {
        matches!(self, Self::SingleAsset { .. })
    }

    pub(crate) fn pick(&self) -> Option<&[u16]> {
        match self {
            Self::SingleAsset { pick } => pick.as_deref(),
            _ => None,
        }
    }

    /// Bands chosen for the operands of a named preset: the request's `bidx`, which a pgSTAC item
    /// route passes over, else the asset's own. Empty leaves it to the default bands.
    pub(crate) fn preset_bidx<'a>(
        &'a self,
        route_mode: StacRouteMode<'_>,
        bidx: &'a [u16],
    ) -> &'a [u16] {
        if bidx.is_empty() || route_mode.is_pgstac_item() {
            self.pick().unwrap_or(&[])
        } else {
            bidx
        }
    }

    pub(crate) fn prepare(
        names: &[String],
        entry_opts: &[(Option<String>, Option<Vec<u16>>)],
        route_mode: StacRouteMode<'_>,
        expr_raw: Option<&str>,
        has_rewritten_expr: bool,
    ) -> Result<Self, TilerError> {
        if names.len() == 1 && has_rewritten_expr {
            match entry_opts {
                [(None, Some(sel))] => {
                    return Ok(Self::SingleAsset {
                        pick: Some(sel.clone()),
                    });
                }
                _ if entry_opts
                    .iter()
                    .all(|(own, sel)| own.is_none() && sel.is_none()) =>
                {
                    return Ok(Self::SingleAsset { pick: None });
                }
                _ => {}
            }
        }
        if !route_mode.is_pgstac_item()
            && names.len() > 1
            && expr_raw.is_some_and(|expr| names_in_expression(expr, names))
        {
            if entry_opts.iter().any(|(own, _)| own.is_some()) {
                return Err(TilerError::BadRequest(
                    "an expression over the results of the assets' own band math takes b1..bn, not asset names"
                        .into(),
                ));
            }
            return Ok(Self::Named);
        }
        Ok(Self::Positional)
    }
}

/// Which bands a `/stac/point` or `/stac/points` request reads of each asset.
///
/// `|bidx=`, `|expression=`, and the `bidx`/`expression` of a one-asset request name source bands,
/// and so need all of them. Any other request stacks the data bands and numbers the stack.
#[allow(clippy::too_many_arguments)]
pub fn stac_point_bands(
    names: &[String],
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    stac_prefix: &str,
    expr_raw: Option<&str>,
    has_rewritten_expr: bool,
    asset_as_band: bool,
    bidx: &[u16],
) -> Result<Vec<PointBands>, TilerError> {
    let mode = PointStackMode::prepare(
        names,
        entry_opts,
        StacRouteMode::from_prefix(stac_prefix),
        expr_raw,
        has_rewritten_expr,
    )?;
    let whole_request =
        names.len() == 1 && !asset_as_band && (mode.is_single_asset() || !bidx.is_empty());
    Ok(entry_opts
        .iter()
        .map(|(own, sel)| PointBands::for_request(own.is_some() || sel.is_some() || whole_request))
        .collect())
}

/// The source band number in a sampled `bN` name, or the 1-based `position` for other names.
pub(crate) fn sampled_band_number(name: Option<&str>, position: usize) -> u16 {
    name.and_then(|n| n.strip_prefix('b')?.parse().ok())
        .unwrap_or(position as u16)
}

/// Validate that an asset produces at most one band when `asset_as_band` is set.
pub(crate) fn validate_asset_as_band_single(
    name: &str,
    own: Option<&str>,
    sel: Option<&[u16]>,
    band_count: usize,
) -> Result<(), TilerError> {
    let gives = match (own, sel) {
        (Some(own), _) => expression_parts(own).count(),
        (None, Some(sel)) => sel.len(),
        (None, None) => band_count,
    };
    if gives > 1 {
        return Err(TilerError::BadRequest(format!(
            "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
        )));
    }
    Ok(())
}

/// Rewrite an asset-named STAC expression into stacked 1-based band indices (`b1..bn`).
pub(crate) fn rewrite_named_stac_point_expr(
    expr: &str,
    asset_names: &[String],
    stacked_bands: &[Vec<u16>],
) -> Result<String, TilerError> {
    let offsets = stacked_band_offsets(stacked_bands);
    rewrite_stac_expr_to(expr, asset_names, |asset, name, band| {
        let place = match band {
            None => Some(0),
            Some(k) => stacked_bands[asset - 1]
                .iter()
                .position(|&b| usize::from(b) == k),
        };
        place.map(|p| offsets[asset - 1] + p + 1).ok_or_else(|| {
            TilerError::BadRequest(format!(
                "band {} of asset '{name}' is not read",
                band.unwrap_or(0)
            ))
        })
    })
}

/// Rewrite an expression over a lone asset read with `|bidx=` to the file's own bands: `bN` is the
/// `N`th of `sel`, `<asset>_bN` is the file's band `N`, and the bare asset name is the first of
/// `sel`. A pgSTAC item route has no asset names in expressions.
pub(crate) fn rewrite_picked_point_expr(
    expr: &str,
    asset_names: &[String],
    sel: &[u16],
    route_mode: StacRouteMode<'_>,
) -> Result<String, TilerError> {
    let read = if route_mode.is_pgstac_item() {
        &[]
    } else {
        asset_names
    };
    rewrite_stac_expr_with(
        expr,
        read,
        |_, name, band| match band {
            Some(k) if sel.iter().any(|&b| usize::from(b) == k) => Ok(k),
            Some(k) => Err(TilerError::BadRequest(format!(
                "band {k} of asset '{name}' is not read"
            ))),
            None => Ok(sel.first().map_or(1, |&b| usize::from(b))),
        },
        |k| match sel.get(k.wrapping_sub(1)) {
            Some(&b) => Ok(Some(usize::from(b))),
            None => Err(TilerError::BadRequest(format!(
                "band {k} out of range for asset '{}' ({} bands chosen)",
                asset_names[0],
                sel.len()
            ))),
        },
    )
}

/// Assemble and evaluate a single-item STAC `/stac/point/{lon},{lat}` response from sampled
/// per-asset point JSON values, each read with the bands [`stac_point_bands`] gives.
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
    default_bands: &[DefaultBands],
    (x, y): (f64, f64),
) -> Result<Value, TilerError> {
    let mut all_vals = Vec::new();
    // `all_names` numbers each band for expressions; `all_descs` is what a plain stack reports.
    let mut all_names = Vec::new();
    let mut all_descs = Vec::new();
    let route_mode = StacRouteMode::from_prefix(stac_prefix);
    let mode = PointStackMode::prepare(
        &names,
        &entry_opts,
        route_mode,
        expr_raw,
        rewritten_expr.is_some(),
    )?;
    // A lone asset is read whole; anything else is a stack of the bands chosen.
    let source = match default_bands {
        [only] if mode.is_single_asset() => Some(*only),
        _ => None,
    };
    let mut used_asset_bidx = false;
    let asset_names = names.clone();
    let mut stacked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, pt), (own, sel)) in names.into_iter().zip(ordered).zip(entry_opts) {
        let mut on_stack: Vec<u16> = Vec::new();
        // Band `b`, described by entry `i` of the asset's point response.
        let described = |i: usize, b: u16| {
            pt.as_ref()
                .and_then(|p| p["band_descriptions"][i].as_str())
                .filter(|d| !d.is_empty())
                .map_or_else(|| format!("{name}_b{b}"), |d| format!("{name}_{d}"))
        };
        if let Some(vs) = pt.as_ref().and_then(|p| p["values"].as_array()) {
            if asset_as_band {
                validate_asset_as_band_single(&name, own.as_deref(), sel.as_deref(), vs.len())?;
            }
            if !mode.is_single_asset()
                && let Some(expr_str) = own.as_deref()
            {
                let start = all_vals.len();
                let mut inputs_valid = true;
                for expr in expression_parts(expr_str) {
                    let prog = ExprProgram::compile(expr).map_err(TilerError::BadRequest)?;
                    let val = eval_point_expr_prog(&prog, vs, &mut inputs_valid, |b| {
                        format!(
                            "expression references b{b} out of range for asset '{name}' (dataset has {} bands)",
                            vs.len()
                        )
                    })?;
                    all_vals.push(val);
                    all_names.push(format!("{name}_{expr}"));
                    all_descs.push(format!("{name}_{expr}"));
                    on_stack.push(0);
                }
                if all_vals.len() - start > 1 && !inputs_valid {
                    all_vals[start..].fill(Value::Null);
                }
            } else if !mode.is_single_asset()
                && let Some(sel) = sel.as_deref()
            {
                used_asset_bidx = true;
                let iter_sel = if asset_as_band {
                    &sel[..sel.len().min(1)]
                } else {
                    sel
                };
                for &b in iter_sel {
                    if b == 0 || (b as usize) > vs.len() {
                        return Err(TilerError::BadRequest(format!(
                            "band {b} out of range for asset '{name}' (dataset has {} bands)",
                            vs.len()
                        )));
                    }
                    all_vals.push(vs[(b as usize) - 1].clone());
                    if asset_as_band {
                        all_names.push(name.clone());
                        all_descs.push(name.clone());
                    } else {
                        all_names.push(format!("{name}_b{b}"));
                        all_descs.push(described(usize::from(b) - 1, b));
                    }
                    on_stack.push(b);
                }
            } else if asset_as_band && mode.pick().is_none() {
                if let Some(v) = vs.first() {
                    all_vals.push(v.clone());
                    all_names.push(name.clone());
                    all_descs.push(name.clone());
                    on_stack.push(1);
                }
            } else {
                let read = pt.as_ref().map(|p| &p["band_names"]);
                for (i, v) in vs.iter().enumerate() {
                    let b = sampled_band_number(read.and_then(|r| r[i].as_str()), i + 1);
                    all_vals.push(v.clone());
                    if asset_as_band {
                        all_names.push(name.clone());
                        all_descs.push(name.clone());
                    } else {
                        all_names.push(format!("{name}_b{b}"));
                        all_descs.push(described(i, b));
                    }
                    on_stack.push(b);
                }
            }
        }
        stacked.push(on_stack);
    }
    let stack_names = all_names.clone();
    let rewritten_expr = match (expr_raw, &mode) {
        (Some(expr), PointStackMode::Named) => {
            Some(rewrite_named_stac_point_expr(expr, &asset_names, &stacked)?)
        }
        (Some(expr), PointStackMode::SingleAsset { pick: Some(sel) }) => Some(
            rewrite_picked_point_expr(expr, &asset_names, sel, route_mode)?,
        ),
        _ => rewritten_expr,
    };
    let all_vals_len = all_vals.len();
    let band_names: Vec<String> = (1..=all_vals_len).map(|i| format!("b{i}")).collect();
    let mut pt_json = json!({
        "coordinates": [x, y],
        "values": all_vals,
        "band_names": band_names,
        "band_descriptions": all_descs,
    });
    let point_bidx: &[u16] = if used_asset_bidx && rewritten_expr.is_none() {
        &[]
    } else {
        bidx
    };
    let stack = (all_vals_len as u16).into();
    filter_point_bands(
        &mut pt_json,
        rewritten_expr.as_deref(),
        point_bidx,
        mode.preset_bidx(route_mode, bidx),
        source.unwrap_or(stack),
    )?;
    if let Some(request) = if mode.pick().is_some() {
        rewritten_expr.as_deref()
    } else {
        expr_raw
    } {
        let described: Vec<Value> = expression_parts(request)
            .map(|part| {
                json!(substitute_band_tokens(part, |k| {
                    let token = format!("b{k}");
                    if mode.pick().is_none()
                        && !route_mode.is_pgstac_item()
                        && asset_names.contains(&token)
                    {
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

/// Name multi-epoch `t{n}:{asset}_b{b}` slots by the GDAL description of their band. `assets` and
/// `slot_bands` are those of `finalize_multi_epoch_expr`, one per slot.
pub fn describe_multi_epoch_slots<S: cogzilla_io::ByteStore>(
    assets: &[crate::stac::StacRasterAsset<S>],
    slot_bands: Option<&[u16]>,
    slot_descriptions: Vec<String>,
) -> Vec<String> {
    slot_descriptions
        .into_iter()
        .zip(assets)
        .enumerate()
        .map(|(i, (slot, asset))| {
            let b = slot_bands.map_or(1, |bands| bands[i]);
            match (asset, slot.strip_suffix(&format!("_b{b}"))) {
                (crate::stac::StacRasterAsset::Cog(cog), Some(stem)) => {
                    format!(
                        "{stem}_{}",
                        crate::point_batch::cog_band_description(cog, b)
                    )
                }
                _ => slot,
            }
        })
        .collect()
}

/// Assemble and evaluate a multi-epoch STAC `/stac/point/{lon},{lat}` response.
///
/// `ordered` holds every source band of each asset, as `fanout_stac_point_queries` returns them.
#[allow(clippy::too_many_arguments)]
pub fn assemble_multi_epoch_stac_point(
    explicit_bidxs: &[Option<Vec<u16>>],
    default_bands: &[impl Into<DefaultBands> + Copy],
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
        let picked: Vec<u16> = match explicit_bidx {
            Some(b) => b.clone(),
            None if asset_as_band => vec![1],
            None => default_bands[idx].into().iter().collect(),
        };
        for b in picked {
            all_vals.push(
                vs_opt
                    .and_then(|vs| vs.get((b - 1) as usize))
                    .cloned()
                    .unwrap_or(Value::Null),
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
    // `bidx` chose the slots, so presets read those from the first.
    let slots = (slot_descriptions.len() as u16).into();
    filter_point_bands(&mut pt_json, rewritten_expr, point_bidx, &[], slots)?;
    if let Some(rw) = rewritten_expr {
        let described: Vec<Value> = expression_parts(rw)
            .map(|part| {
                json!(substitute_band_tokens(part, |k| slot_descriptions
                    .get(k.wrapping_sub(1))
                    .cloned()))
            })
            .collect();
        pt_json["band_descriptions"] = Value::Array(described);
    }
    Ok(pt_json)
}

#[cfg(test)]
mod tests;
