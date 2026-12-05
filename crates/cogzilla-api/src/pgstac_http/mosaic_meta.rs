//! Mosaic metadata document builders and parameter parsers for titiler-pgstac routes
//! (WMTS, TileJSON, OGC Tilesets, `/info`, statistics GeoJSON assembly, and temporal window registration).

use serde_json::{Value, json};

use crate::api::ogc_docs::{
    OgcTilesetSpec, TILING_SCHEME_REL, build_ogc_tileset_doc, build_ogc_tilesets_list_doc,
};
use crate::api::parsing::QueryParseError;
use super::query_params::{ParamError, parse_bool_strict, query_value, tile_bounds_error};
use super::search_meta::{
    PgStacWmtsRenderSpec, encoded_query, info_links, is_doc_negotiation_param, quote_plus,
    render_wmts_xml, search_json, unknown_asset_message,
};
use cogzilla_pgstac::{MosaicItem, PgStac, PgStacError, SearchRecord};

/// Parameters for [`build_wmts_xml`].
#[derive(Debug, Clone, Copy)]
pub struct PgStacWmtsRequest<'a> {
    pub host: &'a str,
    pub base: &'a str,
    pub raw_query: &'a str,
    pub title: &'a str,
    pub bounds: [f64; 4],
    pub minzoom: i64,
    pub maxzoom: i64,
}

/// Validate and parse WMTS parameters and assemble the layer list, then render XML.
pub fn build_wmts_xml(
    req: &PgStacWmtsRequest<'_>,
    default_layers: Vec<(String, String)>,
    pairs: &[(String, String)],
    query_key_norm: impl Fn(&str) -> String,
) -> Result<String, ParamError> {
    let PgStacWmtsRequest {
        host,
        base,
        raw_query,
        title,
        bounds,
        minzoom,
        maxzoom,
    } = *req;
    const TMS: &str = "WebMercatorQuad";
    let of_tiles: Vec<(String, String)> =
        pairs.iter().filter(|(k, _)| k != "tilesize").cloned().collect();
    if tile_bounds_error(&of_tiles).is_some() {
        return Err(ParamError::BadRequest(
            "a parameter of the tiles this document describes is not valid".into(),
        ));
    }
    let tile_format = query_value(pairs, "tile_format").unwrap_or("png");
    let media_type = match tile_format {
        "png" | "pngraw" | "jpeg" | "jpg" | "webp" | "npy" | "tif" | "tiff" => {
            crate::api::ogc_docs::wmts_media_type(tile_format)
        }
        "jp2" => {
            return Err(ParamError::BadRequest(format!(
                "tile_format={tile_format} is not supported on pgSTAC routes (use png, pngraw, jpg, jpeg, webp, tif, tiff or npy)"
            )));
        }
        _ => {
            return Err(ParamError::invalid(
                "query",
                "tile_format",
                "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'",
            ));
        }
    };
    let use_epsg = match query_value(pairs, "use_epsg").map(parse_bool_strict) {
        None => false,
        Some(Some(b)) => b,
        Some(None) => {
            return Err(ParamError::invalid(
                "query",
                "use_epsg",
                "Input should be a valid boolean",
            ));
        }
    };
    let mut zoom_override = None;
    for (_, v) in pairs.iter().filter(|(k, _)| k == "zooms") {
        let parsed = v.split_once("::").and_then(|(tms, range)| {
            let (lo, hi) = range.split_once(',')?;
            Some((tms, lo.trim().parse::<i64>().ok()?, hi.trim().parse::<i64>().ok()?))
        });
        match parsed {
            Some((TMS, lo, hi)) => zoom_override = Some((lo, hi)),
            Some(_) => {}
            None => {
                return Err(ParamError::invalid(
                    "query",
                    "zooms",
                    "Value error, invalid zooms: expected tileMatrixSetId::minzoom,maxzoom",
                ));
            }
        }
    }

    let mut layers: Vec<(String, String, (i64, i64))> = default_layers
        .into_iter()
        .map(|(name, qs)| {
            let qs: Vec<&str> = qs
                .split('&')
                .filter(|kv| kv.split_once('=').is_none_or(|(k, _)| query_key_norm(k) != "tilesize"))
                .collect();
            (name, qs.join("&"), (minzoom, maxzoom))
        })
        .collect();
    const NOT_TILE_PARAMS: [&str; 10] = [
        "tile_format", "use_epsg", "tilesize", "zooms", "service", "request", "acceptversions",
        "sections", "updatesequence", "acceptformats",
    ];
    if query_value(pairs, "assets").is_some() {
        let qs: Vec<String> = pairs
            .iter()
            .filter(|(k, _)| !NOT_TILE_PARAMS.contains(&k.to_ascii_lowercase().as_str()))
            .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
            .collect();
        layers.push(("default".into(), qs.join("&"), zoom_override.unwrap_or((minzoom, maxzoom))));
    }
    if layers.is_empty() {
        return Err(ParamError::BadRequest(
            "Could not find any valid layers in metadata or construct one from Query Parameters."
                .into(),
        ));
    }

    Ok(render_wmts_xml(
        &PgStacWmtsRenderSpec {
            host,
            base,
            raw_query,
            title,
            bounds,
            tile_format,
            media_type,
            use_epsg,
        },
        &layers,
    ))
}

fn build_pgstac_tileset_entry(
    host: &str,
    base: &str,
    tms: &str,
    crs_uri: &str,
    bounds: [f64; 4],
    qs: &str,
    limits: Option<Vec<Value>>,
) -> Value {
    let with_qs = |url: String| if qs.is_empty() { url } else { format!("{url}?{qs}") };
    let is_detail = limits.is_some();
    let self_href = format!("{host}{base}/tiles/{tms}");
    let tile_href = with_qs(format!("{host}{base}/tiles/{tms}/%7Bz%7D/%7Bx%7D/%7By%7D"));
    let tile_link = if is_detail {
        json!({ "href": tile_href, "rel": "tile", "templated": true, "title": "Templated link for retrieving Raster tiles" })
    } else {
        json!({ "href": tile_href, "rel": "tile", "title": "Templated link for retrieving Raster tiles" })
    };
    let mut links = vec![
        json!({ "href": if is_detail { self_href } else { with_qs(self_href) }, "rel": "self", "type": "application/json", "title": format!("Tileset tiled using {tms} TileMatrixSet") }),
        tile_link,
        json!({ "href": format!("{host}/tileMatrixSets/{tms}"), "rel": TILING_SCHEME_REL, "type": "application/json", "title": format!("Definition of '{tms}' tileMatrixSet") }),
    ];
    if is_detail {
        links.push(json!({ "href": with_qs(format!("{host}{base}/{tms}/map.html")), "rel": "data", "type": "text/html", "title": format!("Map viewer for '{tms}' tileMatrixSet") }));
    }
    build_ogc_tileset_doc(OgcTilesetSpec {
        title: format!("tileset tiled using {tms} TileMatrixSet"),
        crs: crs_uri,
        bounds,
        bbox_crs: "http://www.opengis.net/def/crs/EPSG/0/4326",
        id: None,
        tile_matrix_set_id: None,
        tile_matrix_set_uri: None,
        access_constraints: Some("unclassified"),
        limits,
        links,
    })
}

/// Build the JSON body for `GET {base}/tiles/{tms}`.
pub fn build_tileset_doc(
    host: &str,
    base: &str,
    tms: &str,
    crs_uri: &str,
    limits: Vec<Value>,
    bounds: [f64; 4],
    pairs: &[(String, String)],
) -> Value {
    let qs = encoded_query(pairs);
    build_pgstac_tileset_entry(host, base, tms, crs_uri, bounds, &qs, Some(limits))
}

/// Build the JSON body for `GET {base}/tiles`.
pub fn build_tilesets_doc<'a>(
    host: &str,
    base: &str,
    tms_entries: impl IntoIterator<Item = (&'a str, &'a str)>,
    bounds: [f64; 4],
    pairs: &[(String, String)],
) -> Value {
    let qs = encoded_query(pairs);
    build_ogc_tilesets_list_doc(
        tms_entries
            .into_iter()
            .map(|(tms, crs_uri)| build_pgstac_tileset_entry(host, base, tms, crs_uri, bounds, &qs, None)),
    )
}

/// Build the TileJSON 3.0.0 document for `GET {base}/{tms}/tilejson.json`.
pub fn build_tilejson_doc(
    host: &str,
    base: &str,
    tms: &str,
    minzoom: i64,
    maxzoom: i64,
    bounds: [f64; 4],
    pairs: &[(String, String)],
) -> Value {
    let dropped = ["tilematrixsetid", "tile_format", "tile_scale", "minzoom", "maxzoom"];
    let mut qs: Vec<String> = pairs
        .iter()
        .filter(|(k, v)| {
            !dropped.contains(&k.to_ascii_lowercase().as_str()) && !is_doc_negotiation_param(k, v)
        })
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect();
    if query_value(pairs, "tilesize").is_none() {
        qs.push("tilesize=512".to_string());
    }
    let ext = match query_value(pairs, "tile_format") {
        Some(f) if !f.is_empty() => format!(".{f}"),
        _ => String::new(),
    };
    let origin = crate::api::normalize_http_origin(host);
    let tiles = format!("{origin}{base}/tiles/{tms}/{{z}}/{{x}}/{{y}}{ext}?{}", qs.join("&"));
    let mut out = crate::api::ogc_docs::build_tilejson_3(&crate::api::ogc_docs::TileJsonSpec {
        name: None,
        version: "1.0.0",
        tiles: vec![tiles],
        minzoom,
        maxzoom,
        bounds,
    });
    if let Some(obj) = out.as_object_mut() {
        obj.insert("raster_layers".into(), json!({}));
    }
    out
}

/// Build the JSON body for `GET {base}/info`.
pub fn build_info_doc(host: &str, base: &str, rec: &SearchRecord) -> Value {
    let mut search = search_json(rec);
    if let (true, Some(obj)) = (base.starts_with("/collections/"), search.as_object_mut()) {
        obj.remove("_where");
        obj.remove("orderby");
    }
    json!({ "search": search, "links": info_links(host, base, rec) })
}

/// Assemble one GeoJSON Feature with `statistics`, preserved properties, optional `used_assets`,
/// and optional `id`/`bbox` fields in titiler-pgstac's key order.
pub fn build_statistics_feature(
    feature: &Value,
    posted_geom: Option<&Value>,
    stats: Value,
    used_assets: Option<Vec<String>>,
    copy_id_bbox: bool,
) -> Value {
    let mut properties = serde_json::Map::new();
    properties.insert("statistics".into(), stats);
    for (k, v) in feature.get("properties").and_then(Value::as_object).into_iter().flatten() {
        if k != "statistics" && k != "used_assets" {
            properties.insert(k.clone(), v.clone());
        }
    }
    if let Some(used) = used_assets {
        properties.insert("used_assets".into(), json!(used));
    }
    let mut one = serde_json::Map::new();
    one.insert("type".into(), json!("Feature"));
    one.insert("geometry".into(), posted_geom.unwrap_or(&feature["geometry"]).clone());
    one.insert("properties".into(), Value::Object(properties));
    if copy_id_bbox {
        for key in ["id", "bbox"] {
            if let Some(v) = feature.get(key).filter(|v| !v.is_null()) {
                one.insert(key.into(), v.clone());
            }
        }
    }
    Value::Object(one)
}

/// Wrap computed statistics features into either a single `Feature` or a `FeatureCollection`.
pub fn build_statistics_response(mut out: Vec<Value>, single: bool) -> Value {
    if single {
        out.pop().unwrap_or(Value::Null)
    } else {
        json!({ "type": "FeatureCollection", "features": out })
    }
}

/// Resolve each requested asset's href on a [`MosaicItem`], returning a 404 [`ParamError`] on
/// unknown asset or a 403 [`ParamError::Forbidden`] when a remote item points at a local file.
pub fn resolve_asset_hrefs<'a>(
    item: &MosaicItem,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>, ParamError> {
    names
        .into_iter()
        .map(|name| {
            let href = item
                .asset_href(name)
                .map(|h| h.into_owned())
                .ok_or_else(|| ParamError::NotFoundMsg(unknown_asset_message(name, item)))?;
            item.check_asset_href_remote_policy(&href)
                .map_err(|e| ParamError::Forbidden(e.to_string()))?;
            Ok(href)
        })
        .collect()
}

/// Compile a derived temporal-window search read-only in pgSTAC (cached in memory by
/// `twin|{hash}|{datetime}`), without persisting a row to `pgstac.searches`.
pub async fn register_temporal_window_search(
    pg: &PgStac,
    rec: &SearchRecord,
    datetime: &str,
) -> Result<std::sync::Arc<SearchRecord>, PgStacError> {
    let mut s_obj = rec.search.as_object().cloned().unwrap_or_default();
    s_obj.insert("datetime".into(), Value::String(datetime.to_string()));
    let key = format!("twin|{}|{datetime}", rec.hash);
    pg.compile_search_cached(&key, &Value::Object(s_obj), &rec.metadata)
        .await
}

/// Validated raw mosaic query fields (independent of `cogzilla-kernel` / `cogzilla-catalog`).
#[derive(Debug, Clone)]
pub struct ValidatedMosaicRaw {
    pub assets: Vec<(String, Option<Vec<u16>>, Option<String>)>,
    pub asset_as_band: bool,
    pub limits: cogzilla_pgstac::SearchLimits,
    pub lookup: cogzilla_pgstac::Lookup,
}

/// Parsed query flags for [`validate_mosaic_query_raw`].
#[derive(Debug, Clone, Copy)]
pub struct MosaicQueryRawInput<'a> {
    pub has_assets: bool,
    pub has_percentile_rescale: bool,
    pub buffer: f32,
    pub unscale: bool,
    pub first_non_own_error: Option<&'a QueryParseError>,
    pub max_assets_per_item: usize,
}

/// Validate the pure query-parameter portion of `check_mosaic_query`.
pub fn validate_mosaic_query_raw(
    input: &MosaicQueryRawInput<'_>,
    pairs: &[(String, String)],
    is_valid_colormap: impl Fn(&str) -> bool,
) -> Result<ValidatedMosaicRaw, ParamError> {
    let MosaicQueryRawInput {
        has_assets,
        has_percentile_rescale,
        buffer,
        unscale,
        first_non_own_error,
        max_assets_per_item,
    } = *input;
    if !has_assets {
        return Err(ParamError::Missing("assets"));
    }
    if let Some(map) = query_value(pairs, "colormap")
        && !map.is_empty()
        && !map.trim_start().starts_with(['{', '['])
    {
        return Err(ParamError::BadRequest("Could not parse the colormap value.".into()));
    }
    if let Some(err) = super::query_params::validate_colormap_name(pairs, is_valid_colormap) {
        return Err(err);
    }
    if let Some(e) = first_non_own_error {
        return Err(super::query_params::classify_parse_error(e));
    }
    if has_percentile_rescale {
        return Err(ParamError::BadRequest(
            "rescale=auto / percentile rescale is not supported on multi-scene pgSTAC mosaic routes; supply numeric min,max".into(),
        ));
    }
    for flag in ["unscale", "return_mask"] {
        if query_value(pairs, flag).is_some_and(|v| parse_bool_strict(v).is_none()) {
            return Err(ParamError::invalid("query", flag, "Input should be a valid boolean"));
        }
    }
    let assets = super::query_params::parse_assets_raw(pairs)?;
    if assets.is_empty() {
        return Err(ParamError::Missing("assets"));
    }
    let asset_as_band = match query_value(pairs, "asset_as_band") {
        None => false,
        Some(v) => parse_bool_strict(v)
            .ok_or_else(|| ParamError::invalid("query", "asset_as_band", "Input should be a valid boolean"))?,
    };
    if assets.len() > max_assets_per_item {
        return Err(ParamError::BadRequest(format!(
            "at most {max_assets_per_item} assets per item are supported, got {}",
            assets.len()
        )));
    }
    if buffer > 0.0 {
        return Err(ParamError::BadRequest("parameter 'buffer' is for tiles".into()));
    }
    if unscale && assets.len() > 1 {
        return Err(ParamError::BadRequest(
            "parameter 'unscale' is not supported with more than one asset yet".into(),
        ));
    }
    Ok(ValidatedMosaicRaw {
        assets,
        asset_as_band,
        limits: super::query_params::parse_limits(pairs)?,
        lookup: super::query_params::parse_lookup(pairs)?,
    })
}

/// Parameters for [`query_temporal_window_items`].
#[derive(Debug, Clone, Copy)]
pub struct TemporalWindowQuery<'a> {
    pub windows: &'a [(std::sync::Arc<SearchRecord>, bool)],
    pub geometry: &'a Value,
    pub base_limits: cogzilla_pgstac::SearchLimits,
    pub asset_names: &'a [String],
    pub grid: Option<cogzilla_pgstac::SampleGrid>,
    pub lookup: cogzilla_pgstac::Lookup,
    pub is_intersection: bool,
    pub referenced_epochs: &'a [usize],
}

/// Query pgSTAC items across all temporal windows, disabling early-exit for non-`First` windows.
/// Returns `Ok(None)` when the footprint rule (`is_intersection`) finds no coverage (HTTP 204).
pub async fn query_temporal_window_items(
    pg: &PgStac,
    query: &TemporalWindowQuery<'_>,
) -> Result<Option<Vec<std::sync::Arc<Vec<MosaicItem>>>>, PgStacError> {
    let TemporalWindowQuery {
        windows,
        geometry,
        base_limits,
        asset_names,
        grid,
        lookup,
        is_intersection,
        referenced_epochs,
    } = *query;
    let mut per_win = Vec::with_capacity(windows.len());
    for (search_rec, is_first) in windows {
        let mut lim = base_limits;
        let win_grid = if *is_first {
            grid
        } else {
            lim.exitwhenfull = false;
            lim.skipcovered = false;
            None
        };
        let items = pg
            .items_for_search_pixels(geometry, search_rec, lim, asset_names, win_grid, lookup)
            .await?;
        per_win.push(items);
    }
    let empty = if is_intersection {
        referenced_epochs
            .iter()
            .any(|&ep| per_win.get(ep - 1).is_none_or(|v| v.is_empty()))
    } else {
        referenced_epochs
            .iter()
            .all(|&ep| per_win.get(ep - 1).is_none_or(|v| v.is_empty()))
    };
    if empty {
        return Ok(None);
    }
    Ok(Some(per_win))
}

/// A named scene with its resolved asset hrefs: `(item_name, asset_hrefs)`.
pub type NamedSceneHrefs = (String, Vec<String>);

/// Collect `(item_name, asset_hrefs)` per temporal window, optionally failing on missing assets.
pub fn extract_window_scenes(
    per_win_items: &[std::sync::Arc<Vec<MosaicItem>>],
    asset_names: &[String],
    max_scenes: usize,
    strict_assets: bool,
) -> Result<Vec<Vec<NamedSceneHrefs>>, ParamError> {
    per_win_items
        .iter()
        .map(|items| {
            let mut scenes = Vec::with_capacity(items.len().min(max_scenes));
            for item in items.iter().take(max_scenes) {
                match resolve_asset_hrefs(item, asset_names.iter().map(String::as_str)) {
                    Ok(hrefs) => scenes.push((super::search_meta::item_name(item), hrefs)),
                    Err(e @ ParamError::Forbidden(_)) => return Err(e),
                    Err(_) if strict_assets => {
                        return Err(ParamError::BadRequest(format!(
                            "missing requested asset on item '{}'",
                            super::search_meta::item_name(item)
                        )));
                    }
                    Err(_) => continue,
                }
            }
            Ok(scenes)
        })
        .collect()
}

/// Collect all asset hrefs across temporal windows for freshness checks.
pub fn collect_window_hrefs(
    per_win_items: &[std::sync::Arc<Vec<MosaicItem>>],
    asset_names: &[String],
    max_scenes: usize,
) -> Vec<String> {
    per_win_items
        .iter()
        .flat_map(|items| items.iter().take(max_scenes))
        .filter_map(|it| resolve_asset_hrefs(it, asset_names.iter().map(String::as_str)).ok())
        .flatten()
        .collect()
}

/// Compile derived read-only pgSTAC searches for every temporal window datetime.
pub async fn register_temporal_windows(
    pg: &PgStac,
    rec: &SearchRecord,
    datetimes: &[&str],
) -> Result<Vec<std::sync::Arc<SearchRecord>>, PgStacError> {
    let mut records = Vec::with_capacity(datetimes.len());
    for dt in datetimes {
        records.push(register_temporal_window_search(pg, rec, dt).await?);
    }
    Ok(records)
}

/// Pure path/format/size/query error check for `/collections/{c}/items/{i}/...` before DB lookup.
pub fn validate_item_path_errors(
    is_post: bool,
    rest: &[&str],
    pairs: &[(String, String)],
    pq_errors: &[QueryParseError],
    is_known_tms: impl Fn(&str) -> bool,
    parse_y_ext: impl Fn(&str) -> Option<(u32, Option<&str>)>,
    decode_seg: impl Fn(&str) -> String,
) -> Option<ParamError> {
    let unknown_tms = |tms: &str| {
        (!is_known_tms(tms))
            .then(|| ParamError::invalid("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"))
    };
    let of_path = match rest {
        ["tiles", tms, zs, xs, ys] => unknown_tms(tms).or_else(|| match parse_y_ext(ys) {
            None => Some(ParamError::invalid("path", "y", "Input should be a valid integer")),
            Some((y, ext)) => super::query_params::parse_zxy_raw(zs, xs, y)
                .err()
                .or_else(|| super::query_params::validate_format_ext(ext.filter(|_| ys.contains('.')))),
        }),
        ["tiles", tms] | [tms, "tilejson.json" | "map.html"] => unknown_tms(tms),
        ["point", at] => super::query_params::parse_point_coords(&decode_seg(at)).err(),
        ["bbox", _, dims] => match super::query_params::parse_path_size(dims, pairs) {
            Err(e @ ParamError::Invalid { .. }) => Some(e),
            _ => super::query_params::validate_format_ext(dims.split_once('.').map(|(_, ext)| ext)),
        },
        ["preview", dims] => super::query_params::validate_format_ext(dims.split_once('.').map(|(_, ext)| ext)),
        [one] if one.starts_with("preview.") => super::query_params::validate_format_ext(one.strip_prefix("preview.")),
        _ => None,
    };
    of_path.or_else(|| {
        pq_errors.iter().find_map(|e| {
            let name = e
                .param_name()
                .filter(|name| super::item_meta::item_route_reads(is_post, rest, name))?;
            if matches!(name, "max_size" | "width" | "height") {
                let unread = pairs
                    .iter()
                    .rev()
                    .find(|(k, _)| k == name)
                    .is_some_and(|(_, v)| !super::query_params::py_whole(v));
                let static_name = match name {
                    "max_size" => "max_size",
                    "width" => "width",
                    _ => "height",
                };
                return unread.then(|| ParamError::invalid("query", static_name, "Input should be a valid value"));
            }
            e.is_invalid_value()
                .then(|| super::query_params::classify_parse_error(e))
        })
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn remote_pgstac_item_rejects_local_file_asset_href() {
        let remote_evil = MosaicItem {
            id: "evil".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([(
                "visual".into(),
                serde_json::json!({ "href": "file:///data/private.tif" }),
            )]),
            self_href: Some("https://stac.example/collections/c/items/evil".into()),
        };
        let err = resolve_asset_hrefs(&remote_evil, ["visual"]).unwrap_err();
        assert!(matches!(err, ParamError::Forbidden(_)), "{err:?}");

        // Local/no-self item referencing a local file continues to work.
        let local_item = MosaicItem {
            id: "local".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([(
                "visual".into(),
                serde_json::json!({ "href": "file:///data/local.tif" }),
            )]),
            self_href: None,
        };
        assert_eq!(
            resolve_asset_hrefs(&local_item, ["visual"]).unwrap(),
            vec!["file:///data/local.tif"]
        );

        // Remote item referencing a remote asset succeeds.
        let remote_ok = MosaicItem {
            id: "ok".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([(
                "visual".into(),
                serde_json::json!({ "href": "https://cdn.example/ok.tif" }),
            )]),
            self_href: Some("https://stac.example/collections/c/items/ok".into()),
        };
        assert_eq!(
            resolve_asset_hrefs(&remote_ok, ["visual"]).unwrap(),
            vec!["https://cdn.example/ok.tif"]
        );
    }

    #[test]
    fn validate_item_path_errors_is_message_invariant() {
        let errs = vec![QueryParseError::invalid_value(
            "dst_crs",
            "completely reworded crs error without prefix",
        )];
        let err = validate_item_path_errors(
            false,
            &["bbox", "0,0,1,1.png"],
            &[("dst_crs".into(), "bogus".into())],
            &errs,
            |_| true,
            |_| None,
            |s| s.to_string(),
        )
        .unwrap();
        assert!(matches!(
            err,
            ParamError::Invalid { loc: "query", name: "dst_crs", ref msg } if msg.contains("CRS")
        ));
    }

    #[test]
    fn pgstac_tileset_detail_and_list_wire_parity() {
        let pairs = vec![("assets".into(), "red".into()), ("f".into(), "json".into())];
        let bounds = [-10.0, 20.0, 30.0, 40.0];
        let lim = json!({"tileMatrix": "0", "minTileRow": 0, "maxTileRow": 0, "minTileCol": 0, "maxTileCol": 0});
        let detail = build_tileset_doc(
            "https://h",
            "/searches/s1",
            "WebMercatorQuad",
            "http://www.opengis.net/def/crs/EPSG/0/3857",
            vec![lim.clone()],
            bounds,
            &pairs,
        );
        assert_eq!(
            detail,
            json!({
                "title": "tileset tiled using WebMercatorQuad TileMatrixSet",
                "dataType": "map",
                "crs": "http://www.opengis.net/def/crs/EPSG/0/3857",
                "links": [
                    { "href": "https://h/searches/s1/tiles/WebMercatorQuad", "rel": "self", "type": "application/json", "title": "Tileset tiled using WebMercatorQuad TileMatrixSet" },
                    { "href": "https://h/searches/s1/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=red", "rel": "tile", "templated": true, "title": "Templated link for retrieving Raster tiles" },
                    { "href": "https://h/tileMatrixSets/WebMercatorQuad", "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": "Definition of 'WebMercatorQuad' tileMatrixSet" },
                    { "href": "https://h/searches/s1/WebMercatorQuad/map.html?assets=red", "rel": "data", "type": "text/html", "title": "Map viewer for 'WebMercatorQuad' tileMatrixSet" }
                ],
                "tileMatrixSetLimits": [lim],
                "boundingBox": { "lowerLeft": [-10.0, 20.0], "upperRight": [30.0, 40.0], "crs": "http://www.opengis.net/def/crs/EPSG/0/4326" },
                "accessConstraints": "unclassified"
            })
        );

        let list = build_tilesets_doc(
            "https://h",
            "/searches/s1",
            [("WebMercatorQuad", "http://www.opengis.net/def/crs/EPSG/0/3857")],
            bounds,
            &pairs,
        );
        assert_eq!(
            list,
            json!({
                "tilesets": [{
                    "title": "tileset tiled using WebMercatorQuad TileMatrixSet",
                    "dataType": "map",
                    "crs": "http://www.opengis.net/def/crs/EPSG/0/3857",
                    "links": [
                        { "href": "https://h/searches/s1/tiles/WebMercatorQuad?assets=red", "rel": "self", "type": "application/json", "title": "Tileset tiled using WebMercatorQuad TileMatrixSet" },
                        { "href": "https://h/searches/s1/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=red", "rel": "tile", "title": "Templated link for retrieving Raster tiles" },
                        { "href": "https://h/tileMatrixSets/WebMercatorQuad", "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": "Definition of 'WebMercatorQuad' tileMatrixSet" }
                    ],
                    "boundingBox": { "lowerLeft": [-10.0, 20.0], "upperRight": [30.0, 40.0], "crs": "http://www.opengis.net/def/crs/EPSG/0/4326" },
                    "accessConstraints": "unclassified"
                }]
            })
        );
    }
}
