//! Zarr metadata, dataset inspection, validation, and multiscale level resolution helpers.
//!
//! Pure non-HTTP builders returning `serde_json::Value` so both `cogzilla-server` (`/zarr/*`)
//! and library consumers share a single implementation.

use std::collections::{BTreeMap, BTreeSet};

use cogzilla_proj::CrsModel;
use cogzilla_tms::{ALL_TMS, TmsDef};
use cogzilla_zarr::{
    ArrayMeta, CfTimeUnits, CoordValues, GroupView, MultiscalePyramid, OpenMode, SelectedVariable,
    ShardingConfig, ZarrCaps, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, ZarrVersion,
    parse_sel_params, read_coord_1d_values, read_coord_2d, resolve_sel_indices_values,
};
use serde_json::{Value, json};

use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid_plan::{multiscale_downsample_factor, zoom_range_for_zarr_geo};

/// Resolve the default multiscale base group (`levels[0]`) when no explicit `group` is pinned.
pub fn resolve_default_multiscale_group(
    hierarchy: &ZarrHierarchy,
    explicit_group: Option<&str>,
    variable: Option<&str>,
) -> Option<String> {
    if explicit_group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(hierarchy, &root_g, variable)
    {
        Some(pyr.levels[0].group_path.clone())
    } else {
        explicit_group.map(str::to_string)
    }
}

/// Resolve the best GeoZarr / OME-Zarr multiscale pyramid group for a tile request when no
/// explicit `group` is pinned (#375).
#[allow(clippy::too_many_arguments)]
pub async fn resolve_multiscale_group_for_tile<Z: ZarrStore>(
    caches: &ZarrCaches,
    url: Option<&str>,
    validator: &str,
    store: &Z,
    hierarchy: &ZarrHierarchy,
    explicit_group: Option<&str>,
    variable: Option<&str>,
    dst_crs: &CrsModel,
    tile_bounds: [f64; 4],
    out_dim: u32,
) -> Option<String> {
    let mut effective_group = explicit_group.map(str::to_string);
    if effective_group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(hierarchy, &root_g, variable)
    {
        let base_lvl = &pyr.levels[0];
        if let Ok(base_g) = hierarchy.group(Some(&base_lvl.group_path))
            && let Some(base_meta) = base_g.array(&base_lvl.variable)
            && let Ok(base_geo) = caches
                .resolve_geo_cached(
                    url,
                    validator,
                    store,
                    &base_g,
                    Some(&base_lvl.group_path),
                    &base_lvl.variable,
                    base_meta,
                )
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
        }
    }
    effective_group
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
                    detail: "sel range syntax '..' requires ?temporal_op=...".into(),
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
        "crs": geo.crs.description,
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
            if let CoordValues::Numeric(raw_vals) =
                read_coord_1d_values(store, &group.child_prefix(&t_dim), t_meta).await?
            {
                if decode_times {
                    let iso: Vec<String> = raw_vals.iter().map(|&v| cf.decode_to_iso(v)).collect();
                    info["times"] = json!(iso);
                } else {
                    info["times"] = json!(raw_vals);
                }
            }
        } else if let Some(extra_dim) = sel_var.dims.extra_name()
            && let Some(t_meta) = group.array(extra_dim)
            && let CoordValues::Numeric(raw_vals) =
                read_coord_1d_values(store, &group.child_prefix(extra_dim), t_meta).await?
        {
            info["times"] = json!(raw_vals);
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

/// Build `/zarr/bounds` JSON payload from resolved [`ZarrGeo`].
pub fn build_zarr_bounds_json(geo: &ZarrGeo) -> Value {
    json!({
        "bounds": geo.wgs84_bounds(),
        "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
    })
}

/// Build `/zarr/validate` diagnostic JSON payload for a Zarr variable.
#[allow(clippy::too_many_arguments)]
pub async fn build_zarr_validate_json<Z: ZarrStore>(
    caches: &ZarrCaches,
    url: Option<&str>,
    validator: &str,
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
        OpenMode::V3RootArray => "v3_root_array",
        OpenMode::V2Consolidated => "v2_consolidated",
        OpenMode::V2Walked => "v2_walked",
        OpenMode::V2RootArray => "v2_root_array",
    };
    let sharding = ShardingConfig::from_meta(sel_var.meta)?;
    let codecs: Vec<&str> = sel_var.meta.codecs.iter().map(|c| c.name.as_str()).collect();
    let geo_res = caches
        .resolve_geo_cached(url, validator, store, group, group_path, &sel_var.name, sel_var.meta)
        .await;
    let mut warnings = Vec::new();
    if !hierarchy.is_consolidated() {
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

/// Build the OGC Tilesets list JSON for `/zarr/tiles`.
pub fn build_zarr_tileset_list_json(geo: &ZarrGeo, host: &str, raw_query: &str) -> Value {
    let origin = cogzilla_tms::normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tilesets: Vec<Value> = ALL_TMS
        .iter()
        .map(|tms| {
            json!({
                "title": format!("Zarr tileset ({})", tms.id),
                "dataType": "map",
                "crs": tms.crs_uri,
                "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
                "boundingBox": {
                    "lowerLeft": [wgs84[0], wgs84[1]],
                    "upperRight": [wgs84[2], wgs84[3]],
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
                "links": [
                    {
                        "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                        "rel": "self",
                        "type": "application/json",
                    },
                    {
                        "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                        "rel": "item",
                        "templated": true,
                    },
                ],
            })
        })
        .collect();
    json!({ "tilesets": tilesets })
}

/// Build an OGC Tileset JSON document for `/zarr/tiles/{tms}`.
pub fn build_zarr_tileset_json(
    tms: &TmsDef,
    geo: &ZarrGeo,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = cogzilla_tms::normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let limits: Vec<Value> = (minz..=maxz)
        .filter_map(|z| {
            let m = tms.matrix(z)?;
            let (min_col, max_col, min_row, max_row) = tms.tile_limits_for_wgs84_bounds(m, wgs84);
            Some(json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            }))
        })
        .collect();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    json!({
        "title": format!("Zarr tileset ({})", tms.id),
        "dataType": "map",
        "crs": tms.crs_uri,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
        "tileMatrixSetLimits": limits,
        "boundingBox": {
            "lowerLeft": [wgs84[0], wgs84[1]],
            "upperRight": [wgs84[2], wgs84[3]],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "links": [
            {
                "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                "rel": "self",
                "type": "application/json",
            },
            {
                "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                "rel": "item",
                "templated": true,
            },
        ],
    })
}

/// Build a TileJSON 3.0 document for `/zarr/{tms}/tilejson.json`.
pub fn build_zarr_tilejson(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = cogzilla_tms::normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_url = format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id);
    cogzilla_tms::build_tilejson_3(&cogzilla_tms::TileJsonSpec {
        name: Some(var_name),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs84,
    })
}

/// Build a WMTS 1.0.0 Capabilities XML document for `/zarr/{tms}/WMTSCapabilities.xml`.
#[allow(clippy::too_many_arguments)]
pub fn build_zarr_wmts_xml(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    host: &str,
    raw_query: &str,
    tile_format: &str,
    tile_scale: u32,
    use_epsg: bool,
) -> String {
    let origin = cogzilla_tms::normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let eff_fmt = if tile_format.is_empty() {
        "png"
    } else {
        tile_format
    };
    let scale = tile_scale.clamp(1, 4);
    let scale_str = if scale > 1 {
        format!("@{scale}x")
    } else {
        String::new()
    };
    let tile_q = filter_tile_template_query(raw_query);
    let q_tile = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let q_cap = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let capabilities_url = format!("{origin}/zarr/{}/WMTSCapabilities.xml{q_cap}", tms.id);
    let tile_base_url = format!("{origin}/zarr/tiles/{}", tms.id);
    let tile_template = format!(
        "{origin}/zarr/tiles/{}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{eff_fmt}{q_tile}",
        tms.id
    );
    let layer = cogzilla_tms::WmtsLayerSpec {
        title: var_name,
        identifier: var_name,
        style_id: "default",
        style_title: None,
        bounds: wgs84,
        tms_id: tms.id,
        minzoom: minz,
        maxzoom: maxz,
        media_type: cogzilla_tms::wmts_media_type(eff_fmt),
        tile_template,
    };
    cogzilla_tms::build_wmts_capabilities_xml(&cogzilla_tms::WmtsCapabilitiesSpec {
        service_title: var_name,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base_url,
        tile_scale: scale,
        use_epsg,
        layers: &[layer],
    })
}

fn filter_tile_template_query(raw_query: &str) -> String {
    raw_query
        .split('&')
        .filter(|pair| {
            let k_raw = pair.split('=').next().unwrap_or("");
            let k = if k_raw.contains('%') {
                std::borrow::Cow::Owned(cogzilla_raster::text::percent_decode_lossy(k_raw, true))
            } else {
                std::borrow::Cow::Borrowed(k_raw)
            };
            !pair.is_empty()
                && !matches!(
                    k.as_ref(),
                    "minzoom" | "maxzoom" | "tile_format" | "tile_scale" | "use_epsg" | "zooms"
                )
        })
        .collect::<Vec<_>>()
        .join("&")
}
