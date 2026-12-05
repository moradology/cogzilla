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
                        let iso: Vec<String> =
                            raw_vals.iter().map(|&v| cf.decode_to_iso(v)).collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::Int64(raw_vals) => {
                    if decode_times {
                        let iso: Vec<String> = raw_vals
                            .iter()
                            .map(|&v| cf.decode_to_iso(v as f64))
                            .collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::Uint64(raw_vals) => {
                    if decode_times {
                        let iso: Vec<String> = raw_vals
                            .iter()
                            .map(|&v| cf.decode_to_iso(v as f64))
                            .collect();
                        info["times"] = json!(iso);
                    } else {
                        info["times"] = json!(raw_vals);
                    }
                }
                CoordValues::String(_) => {}
            }
        } else if let Some(extra_dim) = sel_var.dims.extra_name()
            && let Some(t_meta) = group.array(extra_dim)
        {
            match read_coord_1d_values(store, &group.child_prefix(extra_dim), t_meta).await? {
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
            CoordValues::String(strs) => json!(strs),
            CoordValues::Numeric(raw_vals) => {
                if decode_times
                    && let Some(cf) = CfTimeUnits::from_meta(meta)?
                {
                    let iso: Vec<String> = raw_vals.iter().map(|&v| cf.decode_to_iso(v)).collect();
                    json!(iso)
                } else {
                    json!(raw_vals)
                }
            }
            CoordValues::Int64(raw_vals) => {
                if decode_times
                    && let Some(cf) = CfTimeUnits::from_meta(meta)?
                {
                    let iso: Vec<String> = raw_vals
                        .iter()
                        .map(|&v| cf.decode_to_iso(v as f64))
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
                    let iso: Vec<String> = raw_vals
                        .iter()
                        .map(|&v| cf.decode_to_iso(v as f64))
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
mod tests {
    use super::*;

    #[test]
    fn build_zarr_info_geojson_wraps_bounds_and_properties() {
        let info = json!({ "variable": "temp", "width": 4, "height": 4 });
        let feature = build_zarr_info_geojson(info.clone(), [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(feature["type"], "Feature");
        assert_eq!(feature["geometry"]["type"], "Polygon");
        assert_eq!(
            feature["geometry"]["coordinates"],
            json!([[
                [10.0, 20.0],
                [30.0, 20.0],
                [30.0, 40.0],
                [10.0, 40.0],
                [10.0, 20.0],
            ]])
        );
        assert_eq!(feature["properties"], info);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod async_tests {
        use std::sync::Arc;

        use super::*;
        use crate::zarr::store_open::open_store_and_hierarchy_url;
        use cogzilla_io::MemoryByteStore;
        use cogzilla_zarr::select_variable;

        fn f64_le(vals: &[f64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn insert_multiscale_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {
                        "title": "multiscale demo",
                        "multiscales": {
                            "layout": [
                                { "asset": "0" },
                                { "asset": "1" }
                            ]
                        }
                    },
                    "0/.zgroup": { "zarr_format": 2 },
                    "0/.zattrs": {},
                    "0/x/.zarray": {
                        "zarr_format": 2, "shape": [8], "chunks": [8],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "0/x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "0/y/.zarray": {
                        "zarr_format": 2, "shape": [8], "chunks": [8],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "0/y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "0/temp/.zarray": {
                        "zarr_format": 2, "shape": [8, 8], "chunks": [8, 8],
                        "dtype": "<f4", "compressor": null, "fill_value": -9999.0, "order": "C", "filters": null
                    },
                    "0/temp/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["y", "x"],
                        "valid_min": -50.0,
                        "valid_max": 60.0
                    },
                    "1/.zgroup": { "zarr_format": 2 },
                    "1/.zattrs": {},
                    "1/x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "1/x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "1/y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "1/y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "1/temp/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": -9999.0, "order": "C", "filters": null
                    },
                    "1/temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/0/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]));
            mem.insert(format!("{base}/0/y/0"), f64_le(&[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]));
            mem.insert(format!("{base}/1/x/0"), f64_le(&[1.0, 3.0, 5.0, 7.0]));
            mem.insert(format!("{base}/1/y/0"), f64_le(&[7.0, 5.0, 3.0, 1.0]));
        }

        fn insert_3d_and_4d_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": { "Conventions": "CF-1.8" },
                    "time/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "time/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["time"],
                        "units": "days since 2024-01-01"
                    },
                    "level/.zarray": {
                        "zarr_format": 2, "shape": [3], "chunks": [3],
                        "dtype": "<i8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "level/.zattrs": { "_ARRAY_DIMENSIONS": ["level"] },
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp3d/.zarray": {
                        "zarr_format": 2, "shape": [4, 4, 4], "chunks": [4, 4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "temp3d/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["time", "y", "x"],
                        "valid_min": 0.0,
                        "valid_max": 100.0
                    },
                    "temp4d/.zarray": {
                        "zarr_format": 2, "shape": [4, 3, 4, 4], "chunks": [4, 3, 4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "temp4d/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "level", "y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/time/0"), f64_le(&[0.0, 1.0, 2.0, 3.0]));
            let levels: Vec<u8> = [100_i64, 500, 850]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            mem.insert(format!("{base}/level/0"), levels);
            mem.insert(format!("{base}/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_le(&[3.5, 2.5, 1.5, 0.5]));
        }

        #[tokio::test]
        async fn resolve_default_and_tile_multiscale_groups() {
            let mem = MemoryByteStore::new();
            let base = "mem://ms.zarr";
            insert_multiscale_store(&mem, base);

            let caches = Arc::new(ZarrCaches::new());
            let (adapter, hierarchy, revision) =
                open_store_and_hierarchy_url(&mem, &caches, base).await.expect("open");

            // Default multiscale resolves to finest level "0"; explicit group is preserved.
            assert_eq!(
                resolve_default_multiscale_group(&hierarchy, None, Some("temp")).as_deref(),
                Some("0")
            );
            assert_eq!(
                resolve_default_multiscale_group(&hierarchy, Some("1"), Some("temp")).as_deref(),
                Some("1")
            );

            // Tile resolution: fine tile picks "0", coarse tile picks "1", explicit group wins.
            let fine_params = ZarrMultiscaleTileParams {
                caches: &caches,
                url: Some(base),
                revision: &revision,
                store: &adapter,
                hierarchy: &hierarchy,
                explicit_group: None,
                variable: Some("temp"),
                dst_crs: &CrsModel::Geographic,
                tile_bounds: [0.0, 0.0, 8.0, 8.0],
                out_dim: 8,
            };
            assert!(format!("{fine_params:?}").contains("ZarrMultiscaleTileParams"));
            assert_eq!(
                resolve_multiscale_group_for_tile(&fine_params).await.as_deref(),
                Some("0")
            );

            let coarse_params = ZarrMultiscaleTileParams {
                out_dim: 2,
                ..fine_params
            };
            assert_eq!(
                resolve_multiscale_group_for_tile(&coarse_params).await.as_deref(),
                Some("1")
            );

            let explicit_params = ZarrMultiscaleTileParams {
                explicit_group: Some("1"),
                ..fine_params
            };
            assert_eq!(
                resolve_multiscale_group_for_tile(&explicit_params).await.as_deref(),
                Some("1")
            );
        }

        #[tokio::test]
        async fn direct_array_ome_multiscale_tile_resolution_hands_off_selected_variable() {
            let mem = MemoryByteStore::new();
            let base = "mem://ome_direct.zarr";
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {
                        "multiscales": [{
                            "version": "0.4",
                            "datasets": [
                                {
                                    "path": "0",
                                    "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]
                                },
                                {
                                    "path": "1",
                                    "coordinateTransformations": [{"type": "scale", "scale": [2, 2]}]
                                }
                            ]
                        }]
                    },
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [8], "chunks": [8],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [8], "chunks": [8],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "0/.zarray": {
                        "zarr_format": 2, "shape": [8, 8], "chunks": [8, 8],
                        "dtype": "<u2", "compressor": null, "fill_value": 0, "order": "C", "filters": null
                    },
                    "0/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] },
                    "1/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<u2", "compressor": null, "fill_value": 0, "order": "C", "filters": null
                    },
                    "1/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]));
            mem.insert(format!("{base}/y/0"), f64_le(&[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]));

            let caches = Arc::new(ZarrCaches::new());
            let (adapter, hierarchy, revision) =
                open_store_and_hierarchy_url(&mem, &caches, base).await.expect("open");

            // Default multiscale target selects root group "" and finest array "0".
            assert_eq!(
                resolve_default_multiscale_target(&hierarchy, None, None),
                (Some(String::new()), Some("0".to_string()))
            );

            // Fine tile selects ("", "0"); coarse tile selects ("", "1") even when caller passed variable="0".
            let fine_params = ZarrMultiscaleTileParams {
                caches: &caches,
                url: Some(base),
                revision: &revision,
                store: &adapter,
                hierarchy: &hierarchy,
                explicit_group: None,
                variable: Some("0"),
                dst_crs: &CrsModel::Geographic,
                tile_bounds: [0.0, 0.0, 8.0, 8.0],
                out_dim: 8,
            };
            assert_eq!(
                resolve_multiscale_target_for_tile(&fine_params).await,
                (Some(String::new()), Some("0".to_string()))
            );

            let coarse_params = ZarrMultiscaleTileParams {
                out_dim: 2,
                ..fine_params
            };
            assert_eq!(
                resolve_multiscale_target_for_tile(&coarse_params).await,
                (Some(String::new()), Some("1".to_string()))
            );
        }

        #[tokio::test]
        async fn build_zarr_info_json_handles_3d_4d_sel_times_and_errors() {
            let mem = MemoryByteStore::new();
            let base = "mem://nd.zarr";
            insert_3d_and_4d_store(&mem, base);

            let caches = Arc::new(ZarrCaches::new());
            let (adapter, hierarchy, revision) =
                open_store_and_hierarchy_url(&mem, &caches, base).await.expect("open");
            let group = hierarchy.group(None).expect("root group");

            // Non-multiscale store returns None from resolve_default_multiscale_group.
            assert_eq!(resolve_default_multiscale_group(&hierarchy, None, Some("temp3d")), None);

            let sel3d = select_variable(&hierarchy, None, Some("temp3d")).expect("temp3d");
            let geo3d = caches
                .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                    url: Some(base),
                    revision: &revision,
                    store: &adapter,
                    group: &group,
                    group_path: None,
                    variable: "temp3d",
                    meta: sel3d.meta,
                })
                .await
                .expect("geo3d");

            // 3D unpinned with show_times + decode_times.
            let (info, wgs84) = build_zarr_info_json(
                &adapter, None, &sel3d, &group, &geo3d, &[], None, true, true,
            )
            .await
            .expect("info 3d");
            assert_eq!(info["count"], 4);
            assert_eq!(info["width"], 4);
            assert_eq!(info["height"], 4);
            assert_eq!(info["nodata_type"], "Nodata");
            assert_eq!(info["nodata_value"], "nan");
            assert_eq!(info["valid_min"], 0.0);
            assert_eq!(info["valid_max"], 100.0);
            assert_eq!(wgs84, [0.0, 0.0, 4.0, 4.0]);
            let times = info["times"].as_array().expect("decoded times");
            assert_eq!(times.len(), 4);
            assert!(times[0].as_str().unwrap().starts_with("2024-01-01"));

            // show_times with decode_times = false returns raw numeric values.
            let (raw_info, _) = build_zarr_info_json(
                &adapter, None, &sel3d, &group, &geo3d, &[], None, false, true,
            )
            .await
            .expect("info raw times");
            assert_eq!(raw_info["times"], json!([0.0, 1.0, 2.0, 3.0]));

            // 3D with sel narrowing to 2 slices.
            let sel_two = vec!["time=2024-01-01".to_string(), "time=2024-01-03".to_string()];
            let (info_sel, _) = build_zarr_info_json(
                &adapter, None, &sel3d, &group, &geo3d, &sel_two, None, true, false,
            )
            .await
            .expect("info sel");
            assert_eq!(info_sel["count"], 2);
            assert!(info_sel.get("times").is_none());

            // Range syntax without temporal_op is rejected.
            let sel_range = vec!["time=0..2".to_string()];
            let err = build_zarr_info_json(
                &adapter, None, &sel3d, &group, &geo3d, &sel_range, None, false, false,
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("temporal_op"));

            // Range syntax with valid temporal_op collapses count to 1; bogus op fails.
            let (info_op, _) = build_zarr_info_json(
                &adapter, None, &sel3d, &group, &geo3d, &sel_range, Some("mean"), false, false,
            )
            .await
            .expect("info temporal_op");
            assert_eq!(info_op["count"], 1);
            assert!(
                build_zarr_info_json(
                    &adapter, None, &sel3d, &group, &geo3d, &[], Some("bogus_op"), false, false,
                )
                .await
                .is_err()
            );

            // 4D variable: unpinned caps count at 1; fully pinned multiplies counts.
            let sel4d = select_variable(&hierarchy, None, Some("temp4d")).expect("temp4d");
            let (info4d_unpinned, _) = build_zarr_info_json(
                &adapter, None, &sel4d, &group, &geo3d, &[], None, false, false,
            )
            .await
            .expect("info 4d unpinned");
            assert_eq!(info4d_unpinned["count"], 1);
            assert_eq!(info4d_unpinned["nodata_type"], "None");
            assert!(info4d_unpinned["nodata_value"].is_null());

            let sel4d_pinned = vec![
                "time=0".to_string(),
                "level=100".to_string(),
                "level=500".to_string(),
            ];
            let (info4d_pinned, _) = build_zarr_info_json(
                &adapter, None, &sel4d, &group, &geo3d, &sel4d_pinned, None, false, false,
            )
            .await
            .expect("info 4d pinned");
            assert_eq!(info4d_pinned["count"], 2);
        }

        #[tokio::test]
        async fn build_zarr_validate_dataset_dict_and_coordinate_json() {
            let mem = MemoryByteStore::new();
            let base = "mem://meta.zarr";
            insert_3d_and_4d_store(&mem, base);

            let caches = Arc::new(ZarrCaches::new());
            let (adapter, hierarchy, revision) =
                open_store_and_hierarchy_url(&mem, &caches, base).await.expect("open");
            let group = hierarchy.group(None).expect("root group");
            let sel3d = select_variable(&hierarchy, None, Some("temp3d")).expect("temp3d");

            // Validate consolidated store.
            let val_json = build_zarr_validate_json(
                &caches, Some(base), &revision, &adapter, &hierarchy, None, &sel3d, &group,
            )
            .await
            .expect("validate");
            assert_eq!(val_json["valid"], true);
            assert_eq!(val_json["version"], 2);
            assert_eq!(val_json["consolidated"], true);
            assert_eq!(val_json["open_mode"], "v2_consolidated");
            assert_eq!(val_json["regular_grid"], true);
            assert_eq!(val_json["sharded"], false);
            assert!(val_json["geo_error"].is_null());
            assert_eq!(val_json["warnings"], json!([]));

            // Dataset dict summarizes dims, attrs, coords, data_vars, and groups.
            let dict = build_zarr_dataset_dict_json(&group);
            assert_eq!(dict["attrs"]["Conventions"], "CF-1.8");
            assert!(dict["data_vars"].get("temp3d").is_some());
            assert!(dict["data_vars"].get("temp4d").is_some());
            assert!(dict["coords"].get("x").is_some());
            assert!(dict["coords"].get("time").is_some());
            assert_eq!(dict["groups"], json!([]));

            // Coordinate JSON: numeric 1D, CF decoded time, int64 level, and missing coord error.
            let x_coord = build_zarr_coordinate_json(&adapter, &group, "x", false)
                .await
                .expect("x coord");
            assert_eq!(x_coord["name"], "x");
            assert_eq!(x_coord["data"], json!([0.5, 1.5, 2.5, 3.5]));

            let t_iso = build_zarr_coordinate_json(&adapter, &group, "time", true)
                .await
                .expect("time iso");
            assert!(t_iso["data"][0].as_str().unwrap().starts_with("2024-01-01"));

            let t_raw = build_zarr_coordinate_json(&adapter, &group, "time", false)
                .await
                .expect("time raw");
            assert_eq!(t_raw["data"], json!([0.0, 1.0, 2.0, 3.0]));

            let lvl_coord = build_zarr_coordinate_json(&adapter, &group, "level", false)
                .await
                .expect("level coord");
            assert_eq!(lvl_coord["data"], json!([100, 500, 850]));

            assert!(matches!(
                build_zarr_coordinate_json(&adapter, &group, "nonexistent", false).await,
                Err(ZarrError::VariableNotFound { .. })
            ));
        }

        #[tokio::test]
        async fn build_zarr_validate_warns_on_unconsolidated_and_2d_coord_json() {
            let mut store = cogzilla_zarr::MemoryStore::new();
            // Unconsolidated v2 store with 2D lon/lat coordinates.
            store.insert(".zgroup", br#"{"zarr_format":2}"#.to_vec());
            store.insert(".zattrs", b"{}".to_vec());
            store.insert(
                "lon/.zarray",
                json!({
                    "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                })
                .to_string()
                .into_bytes(),
            );
            store.insert(
                "lon/.zattrs",
                json!({ "_ARRAY_DIMENSIONS": ["y", "x"], "standard_name": "longitude" })
                    .to_string()
                    .into_bytes(),
            );
            store.insert(
                "lat/.zarray",
                json!({
                    "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                })
                .to_string()
                .into_bytes(),
            );
            store.insert(
                "lat/.zattrs",
                json!({ "_ARRAY_DIMENSIONS": ["y", "x"], "standard_name": "latitude" })
                    .to_string()
                    .into_bytes(),
            );
            store.insert(
                "sst/.zarray",
                json!({
                    "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                })
                .to_string()
                .into_bytes(),
            );
            store.insert(
                "sst/.zattrs",
                json!({ "_ARRAY_DIMENSIONS": ["y", "x"], "coordinates": "lat lon" })
                    .to_string()
                    .into_bytes(),
            );
            store.insert("lon/0.0", f64_le(&[10.0, 11.0, 10.1, 11.1]));
            store.insert("lat/0.0", f64_le(&[21.0, 21.0, 20.0, 20.0]));

            let caches = Arc::new(ZarrCaches::new());
            let hierarchy = ZarrHierarchy::open(&store).await.expect("open walked v2");
            let group = hierarchy.group(None).expect("root");
            let sel = select_variable(&hierarchy, None, Some("sst")).expect("sst");

            let val_json = build_zarr_validate_json(
                &caches,
                Some("mem://uncons.zarr"),
                &crate::zarr::ZarrSourceRevision::Virtual,
                &store,
                &hierarchy,
                None,
                &sel,
                &group,
            )
            .await
            .expect("validate unconsolidated");
            assert_eq!(val_json["valid"], true);
            assert_eq!(val_json["consolidated"], false);
            assert_eq!(val_json["open_mode"], "v2_walked");
            assert_eq!(val_json["regular_grid"], false);
            let warnings = val_json["warnings"].as_array().unwrap();
            assert!(!warnings.is_empty());

            // 2D coordinate JSON returns row-major 2D array.
            let lon_2d = build_zarr_coordinate_json(&store, &group, "lon", false)
                .await
                .expect("2d lon");
            assert_eq!(lon_2d["data"], json!([[10.0, 11.0], [10.1, 11.1]]));
        }
    }
}
