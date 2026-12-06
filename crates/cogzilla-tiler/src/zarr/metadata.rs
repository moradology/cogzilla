//! Zarr metadata, dataset inspection, validation, and multiscale level resolution helpers.
//!
//! Pure non-HTTP builders returning `serde_json::Value` so both `cogzilla-server` (`/zarr/*`)
//! and library consumers share a single implementation.

use std::collections::{BTreeMap, BTreeSet};

use cogzilla_proj::CrsModel;
use cogzilla_zarr::{
    ArrayMeta, CfTimeUnits, CoordValues, GroupView, MultiscalePyramid, OpenMode, SelectedVariable,
    ShardingConfig, ZarrCaps, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, ZarrVersion,
    parse_sel_params, read_coord_1d_values, read_coord_2d, resolve_sel_indices_values,
};
use serde_json::{Value, json};

use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid_plan::multiscale_downsample_factor;

/// Resolve the default multiscale base `(group_path, variable)` (`levels[0]`) when no explicit
/// `group` is pinned. Preserves both `group_path` and `variable` so direct-array OME-Zarr
/// pyramids (where levels `"0"`, `"1"`, ... share the parent group) hand off the selected array.
pub fn resolve_default_multiscale_target(
    hierarchy: &ZarrHierarchy,
    explicit_group: Option<&str>,
    variable: Option<&str>,
) -> (Option<String>, Option<String>) {
    if explicit_group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(hierarchy, &root_g, variable)
    {
        (
            Some(pyr.levels[0].group_path.clone()),
            Some(pyr.levels[0].variable.clone()),
        )
    } else {
        (
            explicit_group.map(str::to_string),
            variable.map(str::to_string),
        )
    }
}

/// Resolve the default multiscale base group (`levels[0]`) when no explicit `group` is pinned.
pub fn resolve_default_multiscale_group(
    hierarchy: &ZarrHierarchy,
    explicit_group: Option<&str>,
    variable: Option<&str>,
) -> Option<String> {
    resolve_default_multiscale_target(hierarchy, explicit_group, variable).0
}

/// Parameters for [`resolve_multiscale_target_for_tile`] / [`resolve_multiscale_group_for_tile`].
pub struct ZarrMultiscaleTileParams<'a, Z: ZarrStore> {
    pub caches: &'a ZarrCaches,
    pub url: Option<&'a str>,
    pub revision: &'a crate::zarr::cache::ZarrSourceRevision,
    pub store: &'a Z,
    pub hierarchy: &'a ZarrHierarchy,
    pub explicit_group: Option<&'a str>,
    pub variable: Option<&'a str>,
    pub dst_crs: &'a CrsModel,
    pub tile_bounds: [f64; 4],
    pub out_dim: u32,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrMultiscaleTileParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrMultiscaleTileParams")
            .field("url", &self.url)
            .field("explicit_group", &self.explicit_group)
            .field("variable", &self.variable)
            .field("out_dim", &self.out_dim)
            .finish_non_exhaustive()
    }
}

/// Resolve the best GeoZarr / OME-Zarr multiscale pyramid `(group_path, variable)` for a tile
/// request when no explicit `group` is pinned (#375, #1881).
pub async fn resolve_multiscale_target_for_tile<Z: ZarrStore>(
    params: &ZarrMultiscaleTileParams<'_, Z>,
) -> (Option<String>, Option<String>) {
    let ZarrMultiscaleTileParams {
        caches,
        url,
        revision,
        store,
        hierarchy,
        explicit_group,
        variable,
        dst_crs,
        tile_bounds,
        out_dim,
    } = *params;
    let mut effective_group = explicit_group.map(str::to_string);
    let mut effective_variable = variable.map(str::to_string);
    if effective_group.is_none()
        && let Some(pyr) = caches.discover_multiscale_cached(url, revision, hierarchy, variable)
    {
        let base_lvl = &pyr.levels[0];
        if let Ok(base_g) = hierarchy.group(Some(&base_lvl.group_path))
            && let Some(base_meta) = base_g.array(&base_lvl.variable)
            && let Ok(base_geo) = caches
                .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                    url,
                    revision,
                    store,
                    group: &base_g,
                    group_path: Some(&base_lvl.group_path),
                    variable: &base_lvl.variable,
                    meta: base_meta,
                })
                .await
        {
            let base_res = base_geo.nominal_resolution();
            let req_downsample = multiscale_downsample_factor(
                dst_crs,
                tile_bounds,
                out_dim,
                &base_geo.crs.model,
                base_res,
            );
            let chosen = pyr.select_for_downsample(req_downsample);
            effective_group = Some(chosen.group_path.clone());
            effective_variable = Some(chosen.variable.clone());
        }
    }
    (effective_group, effective_variable)
}

/// Resolve the best GeoZarr / OME-Zarr multiscale pyramid group for a tile request when no
/// explicit `group` is pinned (#375).
pub async fn resolve_multiscale_group_for_tile<Z: ZarrStore>(
    params: &ZarrMultiscaleTileParams<'_, Z>,
) -> Option<String> {
    resolve_multiscale_target_for_tile(params).await.0
}

/// Build `/zarr/info` metadata JSON and WGS84 bounds for a selected Zarr variable.
#[allow(clippy::too_many_arguments)]
pub async fn build_zarr_info_json<Z: ZarrStore>(
    store: &Z,
    group_path: Option<&str>,
    sel_var: &SelectedVariable<'_>,
    group: &GroupView<'_>,
    geo: &ZarrGeo,
    sel: &[String],
    temporal_op: Option<&str>,
    decode_times: bool,
    show_times: bool,
) -> Result<(Value, [f64; 4]), ZarrError> {
    let specs = if sel.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel)?
    };
    if temporal_op.is_none() {
        for spec in &specs {
            if spec.values.iter().any(|v| v.contains("..")) {
                return Err(ZarrError::InvalidSel {
                    detail: "sel range syntax '..' requires 'temporal_op'".into(),
                });
            }
        }
    }
    let width = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let height = sel_var.meta.shape[sel_var.dims.y_axis] as u32;

    let count: u32 = if let Some(op_raw) = temporal_op {
        cogzilla_zarr::parse_temporal_op(op_raw)?;
        1
    } else if sel_var.meta.rank() == 2 {
        1
    } else if sel_var.meta.rank() == 3 {
        let mut c = sel_var.dims.non_spatial[0].len as u32;
        for spec in &specs {
            if sel_var.dims.extra_name() == Some(spec.dim.as_str())
                && let Some(coord_meta) = group.array(&spec.dim)
            {
                let vals =
                    read_coord_1d_values(store, &group.child_prefix(&spec.dim), coord_meta).await?;
                let cf = if decode_times && !coord_meta.is_string() {
                    CfTimeUnits::from_meta(coord_meta)?
                } else {
                    None
                };
                let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
                c = idxs.len() as u32;
            }
        }
        c
    } else {
        // For N >= 4, compute selected count when every non-spatial axis is explicitly resolved
        // via ?sel= (or singleton), capping default unpinned /info band count at 1 to avoid
        // materializing huge Cartesian band arrays (e.g. 8152 x 209 = 1.7M entries).
        let mut all_pinned = true;
        let mut prod: u64 = 1;
        for ns in &sel_var.dims.non_spatial {
            if let Some(dname) = ns.name.as_deref()
                && let Some(spec) = specs.iter().find(|s| s.dim == dname)
                && let Some(coord_meta) = group.array(dname)
            {
                let vals =
                    read_coord_1d_values(store, &group.child_prefix(dname), coord_meta).await?;
                let cf = if decode_times && !coord_meta.is_string() {
                    CfTimeUnits::from_meta(coord_meta)?
                } else {
                    None
                };
                let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
                prod = prod.saturating_mul(idxs.len() as u64);
            } else if ns.len == 1 {
                prod = prod.saturating_mul(1);
            } else {
                all_pinned = false;
                break;
            }
        }
        if all_pinned {
            (prod as u32).clamp(1, 1024)
        } else {
            1
        }
    };

    let wgs84 = geo.wgs84_bounds();
    let band_descriptions: Vec<(String, String)> = (1..=count)
        .map(|i| (format!("b{i}"), sel_var.name.clone()))
        .collect();
    let band_metadata: Vec<(String, Value)> = (1..=count)
        .map(|i| (format!("b{i}"), json!(sel_var.meta.attributes)))
        .collect();
    let colorinterp: Vec<&str> = (0..count).map(|_| "undefined").collect();

    let nodata_val = sel_var.meta.effective_nodata();
    let (nodata_type, nodata_json) = match nodata_val {
        None => ("None", Value::Null),
        Some(v) if v.is_nan() => ("Nodata", Value::String("nan".into())),
        Some(v) => ("Nodata", json!(v)),
    };

    let non_spatial_dims: Vec<Value> = sel_var
        .dims
        .non_spatial
        .iter()
        .map(|ns| {
            json!({
                "axis": ns.axis,
                "name": ns.name,
                "size": ns.len,
            })
        })
        .collect();

    let mut info = json!({
        "bounds": geo.bounds,
        "wgs84_bounds": wgs84,
        "crs": geo.crs.info_label(),
        "width": width,
        "height": height,
        "count": count,
        "dtype": sel_var.meta.dtype_label(),
        "driver": "Zarr",
        "nodata_type": nodata_type,
        "nodata_value": nodata_json,
        "band_metadata": band_metadata,
        "band_descriptions": band_descriptions,
        "colorinterp": colorinterp,
        "variable": sel_var.name,
        "group": group_path.unwrap_or(""),
        "dimensions": sel_var.meta.dimension_names,
        "non_spatial_dimensions": non_spatial_dims,
        "attributes": sel_var.meta.attributes,
    });

    if let Some(vmin) = sel_var.valid_min {
        info["valid_min"] = json!(vmin);
    }
    if let Some(vmax) = sel_var.valid_max {
        info["valid_max"] = json!(vmax);
    }

    if show_times {
        let mut chosen_time: Option<(String, &ArrayMeta, CfTimeUnits)> = None;
        for ns in &sel_var.dims.non_spatial {
            if let Some(ref dname) = ns.name
                && let Some(t_meta) = group.array(dname)
                && !t_meta.is_string()
                && let Some(cf) = CfTimeUnits::from_meta(t_meta)?
            {
                let prefer = dname == "time" || dname == "valid_time";
                if prefer || chosen_time.is_none() {
                    chosen_time = Some((dname.clone(), t_meta, cf));
                    if prefer {
                        break;
                    }
                }
            }
        }
        if let Some((t_dim, t_meta, cf)) = chosen_time {
            let vals = read_coord_1d_values(store, &group.child_prefix(&t_dim), t_meta).await?;
            match vals {
                CoordValues::Numeric(raw_vals) => {
                    if decode_times {
                        let iso: Vec<Option<String>> =
                            raw_vals.iter().map(|&v| cf.decode_to_iso(v)).collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::Int64(raw_vals) => {
                    if decode_times {
                        let iso: Vec<Option<String>> = raw_vals
                            .iter()
                            .map(|&v| cf.decode_i128_to_iso(i128::from(v)))
                            .collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::Uint64(raw_vals) => {
                    if decode_times {
                        let iso: Vec<Option<String>> = raw_vals
                            .iter()
                            .map(|&v| cf.decode_i128_to_iso(i128::from(v)))
                            .collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::MaskedInteger(v) => {
                    info["times"] = if decode_times {
                        json!(
                            v.iter()
                                .map(|n| n.and_then(|n| cf.decode_i128_to_iso(n)))
                                .collect::<Vec<_>>()
                        )
                    } else {
                        json!(v)
                    }
                }
                CoordValues::String(_) => {}
            }
        } else if let Some(extra_dim) = sel_var.dims.extra_name()
            && let Some(t_meta) = group.array(extra_dim)
        {
            match read_coord_1d_values(store, &group.child_prefix(extra_dim), t_meta).await? {
                CoordValues::MaskedInteger(v) => info["times"] = json!(v),
                CoordValues::Numeric(raw_vals) => info["times"] = json!(raw_vals),
                CoordValues::Int64(raw_vals) => info["times"] = json!(raw_vals),
                CoordValues::Uint64(raw_vals) => info["times"] = json!(raw_vals),
                CoordValues::String(_) => {}
            }
        }
    }

    Ok((info, wgs84))
}

/// Wrap an `/info` properties object and WGS84 bounds as a GeoJSON Feature.
pub fn build_zarr_info_geojson(info: Value, wgs84: [f64; 4]) -> Value {
    let [minx, miny, maxx, maxy] = wgs84;
    json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny],
            ]],
        },
        "properties": info,
    })
}

/// Build `/zarr/validate` diagnostic JSON payload for a Zarr variable.
#[allow(clippy::too_many_arguments)]
pub async fn build_zarr_validate_json<Z: ZarrStore>(
    caches: &ZarrCaches,
    url: Option<&str>,
    revision: &crate::zarr::cache::ZarrSourceRevision,
    store: &Z,
    hierarchy: &ZarrHierarchy,
    group_path: Option<&str>,
    sel_var: &SelectedVariable<'_>,
    group: &GroupView<'_>,
) -> Result<Value, ZarrError> {
    let version = match hierarchy.version {
        ZarrVersion::V2 => 2,
        ZarrVersion::V3 => 3,
    };
    let open_mode = match hierarchy.open_mode {
        OpenMode::V3Consolidated => "v3_consolidated",
        OpenMode::V3Walked => "v3_walked",
        OpenMode::V3Unlistable => "v3_unlistable",
        OpenMode::V3RootArray => "v3_root_array",
        OpenMode::V2Consolidated => "v2_consolidated",
        OpenMode::V2Walked => "v2_walked",
        OpenMode::V2Unlistable => "v2_unlistable",
        OpenMode::V2RootArray => "v2_root_array",
    };
    let sharding = ShardingConfig::from_meta(sel_var.meta)?;
    let codecs: Vec<&str> = sel_var.meta.codecs.iter().map(|c| c.name.as_str()).collect();
    let geo_res = caches
        .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
            url,
            revision,
            store,
            group,
            group_path,
            variable: &sel_var.name,
            meta: sel_var.meta,
        })
        .await;
    let mut warnings = Vec::new();
    if hierarchy.is_unlistable() {
        warnings.push(
            "store has no consolidated metadata and does not support directory listing; child groups/arrays could not be enumerated",
        );
    } else if !hierarchy.is_consolidated() {
        warnings.push("store has no consolidated metadata; opening requires walking groups");
    }

    let (valid, regular_grid, grid_type, crs_desc, bounds_val, geo_error) = match geo_res {
        Ok(g) => (
            true,
            g.is_regular(),
            Some(g.grid_type_label()),
            Some(g.crs.description.clone()),
            Some(g.bounds),
            None,
        ),
        Err(e) => (false, false, None, None, None, Some(e.to_string())),
    };

    Ok(json!({
        "valid": valid,
        "version": version,
        "consolidated": hierarchy.is_consolidated(),
        "open_mode": open_mode,
        "group": group_path.unwrap_or(""),
        "variable": sel_var.name,
        "shape": sel_var.meta.shape,
        "chunk_shape": sel_var.meta.chunk_shape,
        "inner_chunk_shape": sharding.as_ref().map(|s| &s.inner_chunk_shape),
        "sharded": sharding.is_some(),
        "dtype": sel_var.meta.dtype_label(),
        "codecs": codecs,
        "regular_grid": regular_grid,
        "grid_type": grid_type,
        "crs": crs_desc,
        "bounds": bounds_val,
        "geo_error": geo_error,
        "warnings": warnings,
    }))
}

fn array_summary_json(meta: &ArrayMeta) -> Value {
    json!({
        "dims": meta.dimension_names,
        "shape": meta.shape,
        "chunks": meta.chunk_shape,
        "dtype": meta.dtype_label(),
        "attrs": meta.attributes,
    })
}

/// Build `/zarr/dataset/dict` JSON payload summarizing dimensions, attributes, coordinates,
/// data variables, and subgroups.
pub fn build_zarr_dataset_dict_json(group: &GroupView<'_>) -> Value {
    let dims = group.dimensions();
    let data_vars_set: BTreeSet<String> = group.data_variables().into_iter().collect();

    let mut coords = BTreeMap::new();
    let mut data_vars = BTreeMap::new();
    for (name, meta) in group.arrays() {
        let entry = array_summary_json(meta);
        if data_vars_set.contains(&name) {
            data_vars.insert(name, entry);
        } else {
            coords.insert(name, entry);
        }
    }

    json!({
        "dims": dims,
        "attrs": group.attributes(),
        "coords": coords,
        "data_vars": data_vars,
        "groups": group.subgroups(),
    })
}

/// Read and format `/zarr/dataset/coordinates/{name}` JSON payload (1D numeric/string with
/// optional CF time decoding, or 2D coordinate grid).
pub async fn build_zarr_coordinate_json<Z: ZarrStore>(
    store: &Z,
    group: &GroupView<'_>,
    coord_name: &str,
    decode_times: bool,
) -> Result<Value, ZarrError> {
    let meta = group
        .array(coord_name)
        .ok_or_else(|| ZarrError::VariableNotFound {
            requested: coord_name.to_string(),
            available: group.variable_names(),
        })?;
    let data_val = if meta.rank() == 2 {
        let caps = ZarrCaps::from_env();
        let (w, _h, vals) =
            read_coord_2d(store, &group.child_prefix(coord_name), meta, &caps).await?;
        let rows: Vec<Vec<f64>> = vals
            .chunks(w.max(1) as usize)
            .map(|r| r.to_vec())
            .collect();
        json!(rows)
    } else {
        let coord_vals =
            read_coord_1d_values(store, &group.child_prefix(coord_name), meta).await?;
        match coord_vals {
            CoordValues::MaskedInteger(v) => {
                if decode_times && let Some(cf) = CfTimeUnits::from_meta(meta)? {
                    json!(
                        v.iter()
                            .map(|n| n.and_then(|n| cf.decode_i128_to_iso(n)))
                            .collect::<Vec<_>>()
                    )
                } else {
                    json!(v)
                }
            }
            CoordValues::String(strs) => json!(strs),
            CoordValues::Numeric(raw_vals) => {
                if decode_times
                    && let Some(cf) = CfTimeUnits::from_meta(meta)?
                {
                    let iso: Vec<Option<String>> =
                        raw_vals.iter().map(|&v| cf.decode_to_iso(v)).collect();
                    json!(iso)
                } else {
                    json!(raw_vals)
                }
            }
            CoordValues::Int64(raw_vals) => {
                if decode_times
                    && let Some(cf) = CfTimeUnits::from_meta(meta)?
                {
                    let iso: Vec<Option<String>> = raw_vals
                        .iter()
                        .map(|&v| cf.decode_i128_to_iso(i128::from(v)))
                        .collect();
                    json!(iso)
                } else {
                    json!(raw_vals)
                }
            }
            CoordValues::Uint64(raw_vals) => {
                if decode_times
                    && let Some(cf) = CfTimeUnits::from_meta(meta)?
                {
                    let iso: Vec<Option<String>> = raw_vals
                        .iter()
                        .map(|&v| cf.decode_i128_to_iso(i128::from(v)))
                        .collect();
                    json!(iso)
                } else {
                    json!(raw_vals)
                }
            }
        }
    };
    Ok(json!({
        "name": coord_name,
        "dims": meta.dimension_names,
        "dtype": meta.dtype_label(),
        "attrs": meta.attributes,
        "data": data_val,
    }))
}

#[cfg(test)]
mod tests;
