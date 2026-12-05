//! Pure pgSTAC search, collection, TileJSON, and WMTS metadata/link builders.

use serde_json::{Value, json};

use cogzilla_pgstac::{MosaicItem, SearchRecord, jsonb_key_order};

pub use cogzilla_tiler::deps::raster::text::{percent_encode_plus as quote_plus, python_float, xml_escape};

/// Python's `str()` of a JSON value, which is what `urlencode` writes into a link.
pub fn py_str(v: &Value) -> String {
    fn repr(v: &Value) -> String {
        match v {
            Value::String(s) => format!("'{s}'"),
            other => py_str(other),
        }
    }
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let mut keys: Vec<String> = o.keys().cloned().collect();
            jsonb_key_order(&mut keys);
            let body: Vec<String> = keys.iter().map(|k| format!("'{k}': {}", repr(&o[k]))).collect();
            format!("{{{}}}", body.join(", "))
        }
    }
}

/// Python's `json.dumps` with its default separators, keys in Postgres' jsonb order.
pub fn py_json_dumps(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json_dumps).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let mut keys: Vec<String> = o.keys().cloned().collect();
            jsonb_key_order(&mut keys);
            let body: Vec<String> = keys
                .iter()
                .map(|k| format!("{}: {}", Value::String(k.clone()), py_json_dumps(&o[k])))
                .collect();
            format!("{{{}}}", body.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

/// Python truthiness of a JSON value.
pub fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Serialize a [`SearchRecord`] in titiler-pgstac's JSON shape.
pub fn search_json(rec: &SearchRecord) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("hash".into(), json!(rec.hash));
    out.insert("search".into(), rec.search.clone());
    if let Some(w) = &rec.where_clause {
        out.insert("_where".into(), json!(w));
    }
    if let Some(o) = &rec.orderby {
        out.insert("orderby".into(), json!(o));
    }
    out.insert("lastused".into(), json!(rec.lastused));
    out.insert("usecount".into(), json!(rec.usecount.unwrap_or(0)));
    out.insert("metadata".into(), rec.metadata.clone());
    Value::Object(out)
}

/// The layers a mosaic's `metadata.defaults` describe, as `(name, query_string)`.
pub fn layer_queries(metadata: &Value, adapt: bool) -> Vec<(String, String)> {
    let Some(defaults) = metadata.get("defaults").and_then(Value::as_object) else {
        return Vec::new();
    };
    let as_list = |v: &Value| match v {
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
    };
    let mut names: Vec<String> = defaults.keys().cloned().collect();
    jsonb_key_order(&mut names);
    let mut out = Vec::new();
    for name in names {
        let Some(values) = defaults[&name].as_object() else {
            continue;
        };
        let mut keys: Vec<String> = values.keys().cloned().collect();
        jsonb_key_order(&mut keys);
        let mut params: Vec<(String, Value)> =
            keys.into_iter().map(|k| (k.clone(), values[&k].clone())).collect();
        for key in ["rescale", "colormap", "assets", "asset_bidx"] {
            let Some(pos) = params.iter().position(|(k, _)| k == key) else {
                continue;
            };
            let (_, value) = params.remove(pos);
            if !py_truthy(&value) {
                continue;
            }
            let value = match key {
                "rescale" => Value::Array(
                    as_list(&value)
                        .iter()
                        .map(|r| match r {
                            Value::Array(pair) => {
                                json!(pair.iter().map(py_str).collect::<Vec<_>>().join(","))
                            }
                            other => other.clone(),
                        })
                        .collect(),
                ),
                "colormap" if !value.is_string() => json!(py_json_dumps(&value)),
                "assets" | "asset_bidx" if value.is_string() => json!([value]),
                _ => value,
            };
            params.push((key.to_string(), value));
        }
        let assets: Vec<String> = params
            .iter()
            .find(|(k, _)| k == "assets")
            .map(|(_, v)| as_list(v).iter().map(py_str).collect())
            .unwrap_or_default();
        if assets.is_empty() {
            continue;
        }
        if adapt {
            let mut options: Vec<Vec<String>> = vec![Vec::new(); assets.len()];
            for (key, label) in [("asset_bidx", "bidx"), ("asset_expression", "expression")] {
                let Some(pos) = params.iter().position(|(k, _)| k == key) else {
                    continue;
                };
                let (_, value) = params.remove(pos);
                for entry in as_list(&value) {
                    let entry = py_str(&entry);
                    if let Some((asset, opt)) = entry.split_once('|')
                        && let Some(i) = assets.iter().position(|a| a == asset)
                    {
                        options[i].push(format!("{label}={opt}"));
                    }
                }
            }
            let merged: Vec<Value> = assets
                .iter()
                .zip(&options)
                .map(|(a, o)| if o.is_empty() { json!(a) } else { json!(format!("{a}|{}", o.join("|"))) })
                .collect();
            if let Some(slot) = params.iter_mut().find(|(k, _)| k == "assets") {
                slot.1 = Value::Array(merged);
            }
        }
        let mut qs = Vec::new();
        for (k, v) in &params {
            match v {
                Value::Array(items) => {
                    qs.extend(items.iter().map(|i| format!("{}={}", quote_plus(k), quote_plus(&py_str(i)))));
                }
                other => qs.push(format!("{}={}", quote_plus(k), quote_plus(&py_str(other)))),
            }
        }
        out.push((name, qs.join("&")));
    }
    out
}

pub fn register_links(host: &str, rec: &SearchRecord) -> Value {
    let id = &rec.hash;
    let tilejson = format!("{host}/searches/{id}/{{tileMatrixSetId}}/tilejson.json");
    let mut links = vec![
        json!({ "href": format!("{host}/searches/{id}/info"), "rel": "metadata", "title": "Mosaic metadata" }),
        json!({ "href": tilejson, "rel": "tilejson", "templated": true, "title": "Link for TileJSON (Template URL)" }),
        json!({ "href": format!("{host}/searches/{id}/{{tileMatrixSetId}}/map.html"), "rel": "map", "templated": true, "title": "Link for Map viewer (Template URL)" }),
        json!({ "href": format!("{host}/searches/{id}/WMTSCapabilities.xml"), "rel": "wmts", "title": "WMTS Capabilities link." }),
    ];
    for (name, qs) in layer_queries(&rec.metadata, false) {
        links.push(json!({ "href": format!("{tilejson}?{qs}"), "rel": "tilejson", "templated": true, "title": format!("TileJSON link for `{name}` layer (Template URL).") }));
    }
    Value::Array(links)
}

pub fn info_links(host: &str, base: &str, rec: &SearchRecord) -> Value {
    let layers = layer_queries(&rec.metadata, true);
    let tilejson = format!("{host}{base}/{{tileMatrixSetId}}/tilejson.json");
    let map = format!("{host}{base}/{{tileMatrixSetId}}/map.html");
    let mut links = vec![
        json!({ "href": format!("{host}{base}/info"), "rel": "self", "title": "Mosaic metadata" }),
        json!({ "href": tilejson, "rel": "tilejson", "templated": true, "title": "TileJSON link (Template URL)." }),
    ];
    for (name, qs) in &layers {
        links.push(json!({ "href": format!("{tilejson}?{qs}"), "rel": "tilejson", "templated": true, "title": format!("TileJSON link for `{name}` layer (Template URL).") }));
    }
    links.push(json!({ "href": map, "rel": "map", "templated": true, "title": "Map viewer link (Template URL)." }));
    for (name, qs) in &layers {
        links.push(json!({ "href": format!("{map}?{qs}"), "rel": "map", "templated": true, "title": format!("Map viewer link for `{name}` layer (Template URL).") }));
    }
    links.push(json!({ "href": format!("{host}{base}/WMTSCapabilities.xml"), "rel": "wmts", "title": "WMTS Capabilities link." }));
    Value::Array(links)
}

pub fn list_item_links(host: &str, id: &str) -> Value {
    json!([
        { "href": format!("{host}/searches/{id}/info"), "rel": "metadata", "title": "Mosaic metadata" },
        { "href": format!("{host}/searches/{id}/{{tileMatrixSetId}}/tilejson.json"), "rel": "tilejson", "templated": true, "title": "Link for TileJSON (Template URL)" }
    ])
}

/// Split a `POST /searches/register` body into `(search, metadata)` or return `(field, message)`.
pub fn split_register_body(body: Value) -> Result<(Value, Value), (&'static str, &'static str)> {
    let Value::Object(mut obj) = body else {
        return Err(("", "Input should be a valid dictionary or object"));
    };
    let metadata = match obj.remove("metadata") {
        None | Some(Value::Null) => serde_json::Map::new(),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(("metadata", "Input should be a valid dictionary")),
    };
    let mut metadata: serde_json::Map<String, Value> =
        metadata.into_iter().filter(|(_, v)| !v.is_null()).collect();
    metadata.entry("type".to_string()).or_insert_with(|| json!("mosaic"));

    obj.retain(|_, v| !v.is_null());
    if obj.contains_key("bbox") && obj.contains_key("intersects") {
        return Err(("intersects", "Value error, intersects and bbox parameters are mutually exclusive"));
    }
    match obj.get("filter-lang").and_then(Value::as_str) {
        None | Some("cql2-json") => {}
        Some(_) => return Err(("filter-lang", "Input should be 'cql2-json'")),
    }
    obj.insert("filter-lang".into(), json!("cql2-json"));
    Ok((Value::Object(obj), Value::Object(metadata)))
}

/// Returns true for content-negotiation query parameters (`f=...` or `format=html|json`).
pub fn is_doc_negotiation_param(k: &str, v: &str) -> bool {
    k.eq_ignore_ascii_case("f")
        || (k.eq_ignore_ascii_case("format") && matches!(v.to_ascii_lowercase().as_str(), "html" | "json"))
}

/// The request's query string, re-encoded the way TiTiler writes it into links.
pub fn encoded_query(pairs: &[(String, String)]) -> String {
    pairs
        .iter()
        .filter(|(k, v)| !is_doc_negotiation_param(k, v))
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// An item as titiler-pgstac names it: `{collection}/{id}`.
pub fn item_name(item: &MosaicItem) -> String {
    match &item.collection {
        Some(c) => format!("{c}/{}", item.id),
        None => item.id.clone(),
    }
}

/// Error message for an asset name the item does not have (assets listed in jsonb key order).
pub fn unknown_asset_message(asset: &str, item: &MosaicItem) -> String {
    let mut names: Vec<String> = item.assets.keys().cloned().collect();
    jsonb_key_order(&mut names);
    let known: Vec<String> = names.iter().map(|k| format!("'{k}'")).collect();
    format!("'{asset}' is not valid, should be one of [{}]", known.join(", "))
}

/// Build a closed WGS84 GeoJSON Polygon from `[west, south, east, north]`.
pub fn bbox_polygon([w, s, e, n]: [f64; 4]) -> Value {
    json!({ "type": "Polygon", "coordinates": [[[w, s], [w, n], [e, n], [e, s], [w, s]]] })
}

/// Build pgSTAC mosaic metadata for a collection document and optional narrowing bbox.
pub fn collection_metadata(id: &str, collection: &Value, bbox: Option<Vec<f64>>) -> Value {
    let mut metadata = serde_json::Map::new();
    metadata.insert("type".into(), json!("mosaic"));
    metadata.insert("name".into(), json!(format!("Mosaic for '{id}' Collection")));
    let extent = collection
        .pointer("/extent/spatial/bbox/0")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>());
    if let Some(bounds) = bbox.or(extent) {
        metadata.insert("bounds".into(), json!(bounds));
    }
    if let Some(item_assets) = collection.get("item_assets").and_then(Value::as_object) {
        let mut keys: Vec<String> = item_assets.keys().cloned().collect();
        jsonb_key_order(&mut keys);
        metadata.insert("assets".into(), json!(keys));
    }
    if let Some(renders) = collection.get("renders").and_then(Value::as_object) {
        let mut defaults = serde_json::Map::new();
        for (name, render) in renders {
            let Some(render) = render.as_object() else { continue };
            let mut render = render.clone();
            render.remove("title");
            render.remove("tilematrixsets");
            if let Some(zooms) = render.remove("minmax_zoom")
                && let Some([min, max]) = zooms.as_array().map(Vec::as_slice)
            {
                render.insert("minzoom".into(), min.clone());
                render.insert("maxzoom".into(), max.clone());
            }
            defaults.insert(name.clone(), Value::Object(render));
        }
        metadata.insert("defaults".into(), Value::Object(defaults));
    }
    Value::Object(metadata)
}

/// Rows and columns of Web Mercator tiles that touch `bounds` at zoom `z`,
/// handling antimeridian-crossing bounds via `cogzilla-tms` (with a zoom 25–30 fallback).
pub fn tile_limits(z: i64, bounds: [f64; 4]) -> Value {
    use crate::api::ogc_docs::{tile_matrix_limit_json, tile_matrix_limits_json};
    if let Ok(zu8) = u8::try_from(z)
        && let Some(tms) = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad")
        && let Some(m) = tms.matrix(zu8)
    {
        return tile_matrix_limits_json(tms, m, bounds);
    }
    const EPS: f64 = 1e-11;
    const MAX_LAT: f64 = cogzilla_tiler::deps::proj::WEB_MERCATOR_MAX_LAT;
    let z_clamped = z.clamp(0, 30) as u32;
    let n = (1u64 << z_clamped) as f64;
    let last = (1u64 << z_clamped) - 1;
    let col = |lon: f64| (((lon + 180.0) / 360.0 * n).floor().max(0.0) as u64).min(last);
    let row = |lat: f64| {
        let lat = lat.clamp(-MAX_LAT, MAX_LAT).to_radians();
        let y = (1.0 - lat.tan().asinh() / std::f64::consts::PI) / 2.0 * n;
        (y.floor().max(0.0) as u64).min(last)
    };
    let (min_col, max_col) = if bounds[0] > bounds[2] {
        (0, last)
    } else {
        (col(bounds[0]), col(bounds[2] - EPS))
    };
    tile_matrix_limit_json(&z.to_string(), (min_col, max_col, row(bounds[3]), row(bounds[1] + EPS)))
}

/// Compute `tileMatrixSetLimits` JSON entries for a pgSTAC tileset over `minzoom..=maxzoom`.
pub fn pgstac_tile_matrix_set_limits(
    tms_def: &cogzilla_tiler::deps::tms::TmsDef,
    minzoom: i64,
    maxzoom: i64,
    bounds: [f64; 4],
) -> Vec<Value> {
    let lo = minzoom.clamp(0, 30);
    let hi = maxzoom.clamp(0, 30);
    if tms_def.id == "WebMercatorQuad" {
        return (lo..=hi).map(|z| tile_limits(z, bounds)).collect();
    }
    tms_def
        .matrices
        .iter()
        .filter_map(|m| {
            let z = m.id.parse::<i64>().ok()?;
            (lo..=hi)
                .contains(&z)
                .then(|| crate::api::ogc_docs::tile_matrix_limits_json(tms_def, m, bounds))
        })
        .collect()
}

/// Parameters for [`render_wmts_xml`].
#[derive(Debug, Clone, Copy)]
pub struct PgStacWmtsRenderSpec<'a> {
    pub host: &'a str,
    pub base: &'a str,
    pub raw_query: &'a str,
    pub title: &'a str,
    pub bounds: [f64; 4],
    pub tile_format: &'a str,
    pub media_type: &'a str,
    pub use_epsg: bool,
}

/// Render an OGC WMTS 1.0.0 Capabilities XML document for WebMercatorQuad layers.
pub fn render_wmts_xml(
    spec: &PgStacWmtsRenderSpec<'_>,
    layers: &[(String, String, (i64, i64))],
) -> String {
    let PgStacWmtsRenderSpec {
        host,
        base,
        raw_query,
        title,
        bounds,
        tile_format,
        media_type,
        use_epsg,
    } = *spec;
    const TMS: &str = "WebMercatorQuad";
    let origin = crate::api::normalize_http_origin(host);
    let this_url = if raw_query.is_empty() {
        format!("{origin}{base}/WMTSCapabilities.xml")
    } else {
        format!("{origin}{base}/WMTSCapabilities.xml?{raw_query}")
    };
    let eff_media = if media_type == "image/jpg" {
        "image/jpeg"
    } else {
        media_type
    };
    let layer_ids: Vec<String> = layers
        .iter()
        .map(|(name, _, _)| format!("{title}_{TMS}_{name}"))
        .collect();
    let layer_specs: Vec<crate::api::ogc_docs::WmtsLayerSpec<'_>> = layers
        .iter()
        .zip(&layer_ids)
        .map(|((_, qs, (minzoom, maxzoom)), id)| {
            let tile_template = if qs.is_empty() {
                format!("{origin}{base}/tiles/{TMS}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.{tile_format}")
            } else {
                format!("{origin}{base}/tiles/{TMS}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.{tile_format}?{qs}")
            };
            crate::api::ogc_docs::WmtsLayerSpec {
                title: id.as_str(),
                identifier: id.as_str(),
                style_id: id.as_str(),
                style_title: Some(id.as_str()),
                bounds,
                tms_id: TMS,
                minzoom: (*minzoom).clamp(0, 24) as u8,
                maxzoom: (*maxzoom).clamp(0, 24) as u8,
                media_type: eff_media,
                tile_template,
            }
        })
        .collect();

    crate::api::ogc_docs::build_wmts_capabilities_xml(&crate::api::ogc_docs::WmtsCapabilitiesSpec {
        service_title: "Web Map Tile Service by TiTiler",
        capabilities_url: &this_url,
        tile_base_url: &this_url,
        tile_scale: 1,
        use_epsg,
        layers: &layer_specs,
    })
}

/// Build the pgSTAC search and metadata objects for `/collections/{id}`, matching titiler-pgstac.
pub fn build_collection_search<E: std::fmt::Display>(
    id: &str,
    collection: &Value,
    pairs: &[(String, String)],
    looks_like_datetime: impl Fn(&str) -> bool,
    cql2_text_to_json: impl Fn(&str) -> Result<Value, E>,
    cql2_json_to_json: impl Fn(&Value) -> Result<Value, E>,
) -> Result<(Value, Value), super::query_params::ParamError> {
    use super::query_params::{ParamError, query_value};
    let mut search = serde_json::Map::new();
    search.insert("collections".into(), json!([id]));
    search.insert("filter-lang".into(), json!("cql2-json"));
    let mut bbox: Option<Vec<f64>> = None;
    if let Some(v) = query_value(pairs, "ids") {
        search.insert("ids".into(), json!(v.split(',').collect::<Vec<_>>()));
    }
    if let Some(v) = query_value(pairs, "bbox") {
        let nums: Option<Vec<f64>> = v.split(',').map(|n| n.trim().parse::<f64>().ok()).collect();
        match nums {
            Some(n) if n.len() == 4 || n.len() == 6 => {
                search.insert("bbox".into(), json!(n));
                bbox = Some(n);
            }
            _ => {
                return Err(ParamError::invalid("query", "bbox", "Value error, Bounding box must have 4 or 6 numbers"));
            }
        }
    }
    if let Some(v) = query_value(pairs, "datetime") {
        let open = |part: &str| matches!(part, "" | "..");
        let dated = |part: &str| looks_like_datetime(part) || (!part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()));
        if !v.split('/').all(|part| open(part) || dated(part)) || v.split('/').all(open) || v.split('/').count() > 2 {
            return Err(ParamError::invalid("query", "datetime", "Input should be a valid datetime"));
        }
        search.insert("datetime".into(), json!(v));
    }
    if let Some(v) = query_value(pairs, "sortby") {
        let fields: Vec<Value> = v
            .split(',')
            .filter(|f| !f.is_empty())
            .map(|f| match f.as_bytes()[0] {
                b'-' => json!({ "field": &f[1..], "direction": "desc" }),
                b'+' => json!({ "field": &f[1..], "direction": "asc" }),
                _ => json!({ "field": f, "direction": "asc" }),
            })
            .collect();
        search.insert("sortby".into(), json!(fields));
    }
    if let Some(v) = query_value(pairs, "query") {
        let parsed: Value = serde_json::from_str(v)
            .map_err(|_| ParamError::invalid("query", "query", "Input should be valid JSON"))?;
        search.insert("query".into(), parsed);
    }
    let filter_lang = query_value(pairs, "filter-lang").unwrap_or("cql2-text");
    if !matches!(filter_lang, "cql2-text" | "cql2-json") {
        return Err(ParamError::invalid("query", "filter-lang", "Input should be 'cql2-text' or 'cql2-json'"));
    }
    if let Some(v) = query_value(pairs, "filter") {
        let parsed: Value = if filter_lang == "cql2-json" {
            serde_json::from_str(v)
                .map_err(|_| ParamError::invalid("query", "filter", "Input should be valid JSON"))?
        } else if v.starts_with('{') {
            let given: Value = serde_json::from_str(v)
                .map_err(|e| ParamError::invalid("query", "filter", format!("invalid CQL2 JSON filter: {e}")))?;
            cql2_json_to_json(&given)
                .map_err(|e| ParamError::invalid("query", "filter", format!("invalid CQL2 JSON filter: {e}")))?
        } else {
            cql2_text_to_json(v)
                .map_err(|e| ParamError::invalid("query", "filter", format!("invalid CQL2 text filter: {e}")))?
        };
        search.insert("filter".into(), parsed);
    }
    Ok((Value::Object(search), collection_metadata(id, collection, bbox)))
}

/// Zoom range and bounds of a mosaic: query string, then search metadata, then WebMercatorQuad defaults.
pub fn mosaic_extent(
    metadata: &Value,
    pairs: &[(String, String)],
) -> Result<(i64, i64, [f64; 4]), super::query_params::ParamError> {
    use super::query_params::{ParamError, py_number, py_whole, query_value};
    let zoom = |name: &'static str| -> Result<Option<i64>, ParamError> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => py_number(v)
                .filter(|_| py_whole(v))
                .map(|n| Some(n as i64))
                .ok_or_else(|| ParamError::invalid("query", name, "Input should be a valid integer")),
        }
    };
    let meta_i64 = |k: &str| metadata.get(k).and_then(Value::as_i64);
    let minzoom = zoom("minzoom")?.or_else(|| meta_i64("minzoom")).unwrap_or(0);
    let maxzoom = zoom("maxzoom")?.or_else(|| meta_i64("maxzoom")).unwrap_or(24);
    let bounds: [f64; 4] = metadata
        .get("bounds")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?, a[3].as_f64()?]))
        .unwrap_or([
            -180.0,
            -cogzilla_tiler::deps::proj::WEB_MERCATOR_MAX_LAT,
            180.0,
            cogzilla_tiler::deps::proj::WEB_MERCATOR_MAX_LAT,
        ]);
    Ok((minzoom, maxzoom, bounds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pgstac_http::query_params::ParamError;
    use std::collections::BTreeMap;

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
    }

    fn sample_record(metadata: Value) -> SearchRecord {
        SearchRecord {
            hash: "abc123".to_string(),
            search: json!({"collections": ["s2"]}),
            where_clause: Some("collection = 's2'".to_string()),
            orderby: Some("datetime DESC".to_string()),
            lastused: Some("2026-01-01T00:00:00Z".to_string()),
            usecount: Some(7),
            metadata,
        }
    }

    #[test]
    fn py_str_json_dumps_and_truthy_match_python_semantics() {
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(false)), "False");
        assert_eq!(py_str(&json!(42)), "42");
        assert_eq!(py_str(&json!("hi")), "hi");
        assert_eq!(py_str(&json!(["a", 1, true])), "['a', 1, True]");
        assert_eq!(py_str(&json!({"bb": 2, "a": "x"})), "{'a': 'x', 'bb': 2}");

        assert_eq!(
            py_json_dumps(&json!({"long_key": [1, "two"], "a": true})),
            r#"{"a": true, "long_key": [1, "two"]}"#
        );

        assert!(!py_truthy(&json!(null)));
        assert!(!py_truthy(&json!(false)));
        assert!(py_truthy(&json!(true)));
        assert!(!py_truthy(&json!(0)));
        assert!(!py_truthy(&json!(0.0)));
        assert!(py_truthy(&json!(-1)));
        assert!(!py_truthy(&json!("")));
        assert!(py_truthy(&json!("x")));
        assert!(!py_truthy(&json!([])));
        assert!(py_truthy(&json!([0])));
        assert!(!py_truthy(&json!({})));
        assert!(py_truthy(&json!({"a": null})));
    }

    #[test]
    fn search_json_includes_optional_fields_and_defaults_usecount() {
        let rec = sample_record(json!({"type": "mosaic"}));
        let j = search_json(&rec);
        assert_eq!(j["hash"], "abc123");
        assert_eq!(j["_where"], "collection = 's2'");
        assert_eq!(j["orderby"], "datetime DESC");
        assert_eq!(j["usecount"], 7);

        let minimal = SearchRecord {
            hash: "h0".into(),
            search: json!({}),
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: json!({}),
        };
        let mj = search_json(&minimal);
        assert!(mj.get("_where").is_none());
        assert!(mj.get("orderby").is_none());
        assert_eq!(mj["usecount"], 0);
    }

    #[test]
    fn layer_queries_formats_defaults_with_and_without_adapt() {
        assert!(layer_queries(&json!({}), false).is_empty());

        let meta = json!({
            "defaults": {
                "rgb": {
                    "assets": ["red", "green"],
                    "asset_bidx": ["red|1"],
                    "asset_expression": "green|b1*2",
                    "rescale": [[0, 255], [0, 100]],
                    "colormap": { "1": [255, 0, 0, 255] }
                },
                "empty_assets": {
                    "assets": [],
                    "rescale": [[0, 1]]
                },
                "bad_type": 123
            }
        });

        let raw = layer_queries(&meta, false);
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].0, "rgb");
        assert!(raw[0].1.contains("assets=red&assets=green"));
        assert!(raw[0].1.contains("asset_bidx=red%7C1"));
        assert!(raw[0].1.contains("rescale=0%2C255&rescale=0%2C100"));
        assert!(raw[0].1.contains("colormap=%7B%221%22%3A+%5B255%2C+0%2C+0%2C+255%5D%7D"));

        let adapted = layer_queries(&meta, true);
        assert_eq!(adapted.len(), 1);
        assert!(adapted[0].1.contains("assets=red%7Cbidx%3D1&assets=green%7Cexpression%3Db1%2A2"));
        assert!(!adapted[0].1.contains("asset_bidx="));
        assert!(!adapted[0].1.contains("asset_expression="));
    }

    #[test]
    fn register_info_and_list_links_structure() {
        let rec = sample_record(json!({
            "defaults": {
                "vis": { "assets": "red", "asset_bidx": "red|1" }
            }
        }));

        let reg = register_links("https://api.example.com", &rec);
        let reg_arr = reg.as_array().unwrap();
        assert_eq!(reg_arr.len(), 5);
        assert_eq!(reg_arr[0]["rel"], "metadata");
        assert_eq!(reg_arr[3]["rel"], "wmts");
        // register_links uses adapt=false so asset_bidx stays separate
        assert!(reg_arr[4]["href"].as_str().unwrap().contains("asset_bidx=red%7C1"));

        let info = info_links("https://api.example.com", "/searches/abc123", &rec);
        let info_arr = info.as_array().unwrap();
        assert_eq!(info_arr.len(), 6);
        assert_eq!(info_arr[0]["rel"], "self");
        // info_links uses adapt=true so asset_bidx is merged into assets
        assert!(info_arr[2]["href"].as_str().unwrap().contains("assets=red%7Cbidx%3D1"));
        assert_eq!(info_arr[4]["rel"], "map");
        assert_eq!(info_arr[5]["rel"], "wmts");

        let list = list_item_links("https://api.example.com", "abc123");
        assert_eq!(list.as_array().unwrap().len(), 2);
    }

    #[test]
    fn split_register_body_validates_and_normalizes() {
        assert_eq!(
            split_register_body(json!([1, 2])).unwrap_err().0,
            ""
        );
        assert_eq!(
            split_register_body(json!({"metadata": "nope"})).unwrap_err().0,
            "metadata"
        );
        assert_eq!(
            split_register_body(json!({"bbox": [0, 0, 1, 1], "intersects": {}})).unwrap_err().0,
            "intersects"
        );
        assert_eq!(
            split_register_body(json!({"filter-lang": "cql2-text"})).unwrap_err().0,
            "filter-lang"
        );

        let (search, meta) = split_register_body(json!({
            "collections": ["s2"],
            "datetime": null,
            "metadata": { "name": "test", "extra": null }
        }))
        .unwrap();
        assert_eq!(search["filter-lang"], "cql2-json");
        assert!(search.get("datetime").is_none());
        assert_eq!(meta["type"], "mosaic");
        assert_eq!(meta["name"], "test");
        assert!(meta.get("extra").is_none());
    }

    #[test]
    fn doc_negotiation_and_encoded_query() {
        assert!(is_doc_negotiation_param("f", "json"));
        assert!(is_doc_negotiation_param("F", "html"));
        assert!(is_doc_negotiation_param("format", "HTML"));
        assert!(is_doc_negotiation_param("FORMAT", "json"));
        assert!(!is_doc_negotiation_param("format", "png"));
        assert!(!is_doc_negotiation_param("assets", "red"));

        let qs = encoded_query(&pairs(&[
            ("assets", "red"),
            ("f", "json"),
            ("format", "html"),
            ("format", "png"),
            ("rescale", "0,100"),
        ]));
        assert_eq!(qs, "assets=red&format=png&rescale=0%2C100");
    }

    #[test]
    fn item_name_unknown_asset_and_bbox_polygon() {
        let mut assets = BTreeMap::new();
        assets.insert("visual".to_string(), json!({}));
        assets.insert("b2".to_string(), json!({}));
        assets.insert("b10".to_string(), json!({}));

        let item = MosaicItem {
            id: "scene1".into(),
            collection: Some("s2".into()),
            bbox: None,
            assets,
            self_href: None,
        };
        assert_eq!(item_name(&item), "s2/scene1");
        assert_eq!(
            unknown_asset_message("nir", &item),
            "'nir' is not valid, should be one of ['b2', 'b10', 'visual']"
        );

        let no_col = MosaicItem { collection: None, ..item };
        assert_eq!(item_name(&no_col), "scene1");

        let poly = bbox_polygon([-10.0, 20.0, 30.0, 40.0]);
        assert_eq!(poly["type"], "Polygon");
        let ring = poly["coordinates"][0].as_array().unwrap();
        assert_eq!(ring.len(), 5);
        assert_eq!(ring[0], ring[4]);
    }

    #[test]
    fn collection_metadata_prefers_explicit_bbox_and_transforms_renders() {
        let col = json!({
            "extent": { "spatial": { "bbox": [[-180.0, -90.0, 180.0, 90.0]] } },
            "item_assets": { "visual": {}, "b2": {}, "b10": {} },
            "renders": {
                "rgb": {
                    "title": "RGB",
                    "tilematrixsets": ["WebMercatorQuad"],
                    "minmax_zoom": [4, 14],
                    "assets": ["visual"]
                },
                "skip": "not-an-object"
            }
        });

        let meta = collection_metadata("s2", &col, Some(vec![0.0, 1.0, 2.0, 3.0]));
        assert_eq!(meta["type"], "mosaic");
        assert_eq!(meta["name"], "Mosaic for 's2' Collection");
        assert_eq!(meta["bounds"], json!([0.0, 1.0, 2.0, 3.0]));
        assert_eq!(meta["assets"], json!(["b2", "b10", "visual"]));
        let rgb = &meta["defaults"]["rgb"];
        assert!(rgb.get("title").is_none());
        assert!(rgb.get("tilematrixsets").is_none());
        assert_eq!(rgb["minzoom"], 4);
        assert_eq!(rgb["maxzoom"], 14);
        assert!(meta["defaults"].get("skip").is_none());

        let meta_default_bbox = collection_metadata("s2", &col, None);
        assert_eq!(meta_default_bbox["bounds"], json!([-180.0, -90.0, 180.0, 90.0]));
    }

    #[test]
    fn tile_limits_and_bounding_box_handle_normal_antimeridian_and_fallback_zoom() {
        let z0 = tile_limits(0, [-180.0, -85.0, 180.0, 85.0]);
        assert_eq!(z0["tileMatrix"], "0");
        assert_eq!(z0["minTileCol"], 0);
        assert_eq!(z0["maxTileCol"], 0);
        assert_eq!(z0["minTileRow"], 0);
        assert_eq!(z0["maxTileRow"], 0);

        // Antimeridian crossing (west > east)
        let anti = tile_limits(2, [170.0, -10.0, -170.0, 10.0]);
        assert_eq!(anti["tileMatrix"], "2");
        assert_eq!(anti["minTileCol"], 0);
        assert_eq!(anti["maxTileCol"], 3);

        // Fallback branch when z > 24 (outside WebMercatorQuad matrix table)
        let high = tile_limits(26, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(high["tileMatrix"], "26");
        assert!(high["minTileCol"].as_u64().unwrap() <= high["maxTileCol"].as_u64().unwrap());

        // Transition across registry max (24) into fallback (25..=26), clamp >30, and non-WebMercator TMS
        let wmq = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad").unwrap();
        let trans = pgstac_tile_matrix_set_limits(wmq, 24, 26, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(trans.len(), 3);
        assert_eq!((&trans[0]["tileMatrix"], &trans[2]["tileMatrix"]), (&json!("24"), &json!("26")));
        let clamped = pgstac_tile_matrix_set_limits(wmq, 30, 35, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(clamped.len(), 1);
        assert_eq!(clamped[0]["tileMatrix"], "30");
        assert!(pgstac_tile_matrix_set_limits(wmq, 10, 5, [0.0, 0.0, 1.0, 1.0]).is_empty());

        let crs84 = cogzilla_tiler::deps::tms::lookup_tms("WorldCRS84Quad").unwrap();
        let non_wm = pgstac_tile_matrix_set_limits(crs84, 0, 1, [-10.0, 20.0, 30.0, 40.0]);
        assert_eq!(non_wm.len(), 2);
        assert_eq!(non_wm[0]["tileMatrix"], "0");
    }

    #[test]
    fn render_wmts_xml_normalizes_media_type_and_builds_layers() {
        let spec = PgStacWmtsRenderSpec {
            host: "example.com/",
            base: "/searches/abc123",
            raw_query: "assets=red",
            title: "s2",
            bounds: [-10.0, 20.0, 30.0, 40.0],
            tile_format: "jpg",
            media_type: "image/jpg",
            use_epsg: false,
        };
        let xml = render_wmts_xml(
            &spec,
            &[
                ("default".into(), "assets=red".into(), (0, 14)),
                ("bare".into(), String::new(), (-2, 30)),
            ],
        );
        assert!(xml.contains("http://example.com/searches/abc123/WMTSCapabilities.xml?assets=red"));
        assert!(xml.contains("image/jpeg"));
        assert!(xml.contains("s2_WebMercatorQuad_default"));
        assert!(xml.contains("s2_WebMercatorQuad_bare"));
        assert!(xml.contains("/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpg?assets=red"));
    }

    #[test]
    fn build_collection_search_parses_all_params_and_validates_errors() {
        let col = json!({});
        let ok_dt = |s: &str| s.contains('-');
        let cql_text = |s: &str| Ok::<Value, &'static str>(json!({"text": s}));
        let cql_json = |v: &Value| Ok::<Value, &'static str>(json!({"wrapped": v}));

        let (search, meta) = build_collection_search(
            "s2",
            &col,
            &pairs(&[
                ("ids", "a,b"),
                ("bbox", "-10,20,30,40"),
                ("datetime", "2024-01-01/.."),
                ("sortby", "-datetime,+id,cloud"),
                ("query", r#"{"eo:cloud_cover":{"lt":10}}"#),
                ("filter", "eo:cloud_cover < 10"),
            ]),
            ok_dt,
            cql_text,
            cql_json,
        )
        .unwrap();

        assert_eq!(search["collections"], json!(["s2"]));
        assert_eq!(search["ids"], json!(["a", "b"]));
        assert_eq!(search["bbox"], json!([-10.0, 20.0, 30.0, 40.0]));
        assert_eq!(search["datetime"], "2024-01-01/..");
        assert_eq!(
            search["sortby"],
            json!([
                {"field": "datetime", "direction": "desc"},
                {"field": "id", "direction": "asc"},
                {"field": "cloud", "direction": "asc"}
            ])
        );
        assert_eq!(search["filter"], json!({"text": "eo:cloud_cover < 10"}));
        assert_eq!(meta["bounds"], json!([-10.0, 20.0, 30.0, 40.0]));

        // JSON filter under cql2-json vs cql2-text
        let (s_json, _) = build_collection_search(
            "s2",
            &col,
            &pairs(&[("filter-lang", "cql2-json"), ("filter", r#"{"op":"="}"#)]),
            ok_dt,
            cql_text,
            cql_json,
        )
        .unwrap();
        assert_eq!(s_json["filter"], json!({"op": "="}));

        let (s_wrapped, _) = build_collection_search(
            "s2",
            &col,
            &pairs(&[("filter", r#"{"op":"="}"#)]),
            ok_dt,
            cql_text,
            cql_json,
        )
        .unwrap();
        assert_eq!(s_wrapped["filter"], json!({"wrapped": {"op": "="}}));

        // Error cases
        assert!(matches!(
            build_collection_search("s2", &col, &pairs(&[("bbox", "1,2,3")]), ok_dt, cql_text, cql_json),
            Err(ParamError::Invalid { name: "bbox", .. })
        ));
        assert!(matches!(
            build_collection_search("s2", &col, &pairs(&[("datetime", "../..")]), ok_dt, cql_text, cql_json),
            Err(ParamError::Invalid { name: "datetime", .. })
        ));
        assert!(matches!(
            build_collection_search("s2", &col, &pairs(&[("query", "{bad")]), ok_dt, cql_text, cql_json),
            Err(ParamError::Invalid { name: "query", .. })
        ));
        assert!(matches!(
            build_collection_search("s2", &col, &pairs(&[("filter-lang", "sql")]), ok_dt, cql_text, cql_json),
            Err(ParamError::Invalid { name: "filter-lang", .. })
        ));
        assert!(matches!(
            build_collection_search(
                "s2",
                &col,
                &pairs(&[("filter", "bad")]),
                ok_dt,
                |_| Err::<Value, _>("parse err"),
                cql_json,
            ),
            Err(ParamError::Invalid { name: "filter", .. })
        ));
    }

    #[test]
    fn mosaic_extent_precedence_and_validation() {
        let meta = json!({
            "minzoom": 3,
            "maxzoom": 15,
            "bounds": [-10.0, 20.0, 30.0, 40.0]
        });
        assert_eq!(
            mosaic_extent(&meta, &[]).unwrap(),
            (3, 15, [-10.0, 20.0, 30.0, 40.0])
        );
        assert_eq!(
            mosaic_extent(&meta, &pairs(&[("minzoom", "1_0"), ("maxzoom", " 18 ")])).unwrap(),
            (10, 18, [-10.0, 20.0, 30.0, 40.0])
        );

        let (minz, maxz, bounds) = mosaic_extent(&json!({"bounds": [1.0, 2.0]}), &[]).unwrap();
        assert_eq!((minz, maxz), (0, 24));
        assert_eq!(bounds[0], -180.0);
        assert_eq!(bounds[2], 180.0);

        assert!(matches!(
            mosaic_extent(&meta, &pairs(&[("minzoom", "3.5")])),
            Err(ParamError::Invalid { name: "minzoom", .. })
        ));
        assert!(matches!(
            mosaic_extent(&meta, &pairs(&[("maxzoom", "nope")])),
            Err(ParamError::Invalid { name: "maxzoom", .. })
        ));
    }
}
