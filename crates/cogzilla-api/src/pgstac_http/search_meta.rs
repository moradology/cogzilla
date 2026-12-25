//! Pure pgSTAC search, collection, TileJSON, and WMTS metadata/link builders.

use serde_json::{Value, json};

use cogzilla_pgstac::{MosaicItem, SearchRecord, jsonb_key_order};

pub use cogzilla_tiler::text::{percent_encode_plus as quote_plus, python_float, xml_escape};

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
            let body: Vec<String> = keys
                .iter()
                .map(|k| format!("'{k}': {}", repr(&o[k])))
                .collect();
            format!("{{{}}}", body.join(", "))
        }
    }
}

/// Python's `json.dumps` with its default separators, keys in Postgres' jsonb order.
pub fn py_json_dumps(v: &Value) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(py_json_dumps).collect::<Vec<_>>().join(", ")
        ),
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
pub(crate) fn value_as_list(v: &Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
    }
}

/// Merge `asset_bidx` and `asset_expression` pipe options into an `assets` JSON array.
pub(crate) fn merge_asset_pipe_options(
    assets: &[String],
    mut take_key: impl FnMut(&str) -> Option<Value>,
) -> Value {
    let mut options: Vec<Vec<String>> = vec![Vec::new(); assets.len()];
    for (key, label) in [("asset_bidx", "bidx"), ("asset_expression", "expression")] {
        let Some(value) = take_key(key) else { continue };
        for entry in value_as_list(&value) {
            let entry = py_str(&entry);
            if let Some((asset, opt)) = entry.split_once('|')
                && let Some(i) = assets.iter().position(|a| a == asset)
            {
                options[i].push(format!("{label}={opt}"));
            }
        }
    }
    Value::Array(
        assets
            .iter()
            .zip(&options)
            .map(|(a, o)| {
                if o.is_empty() {
                    json!(a)
                } else {
                    json!(format!("{a}|{}", o.join("|")))
                }
            })
            .collect(),
    )
}

pub fn layer_queries(metadata: &Value, adapt: bool) -> Vec<(String, String)> {
    let Some(defaults) = metadata.get("defaults").and_then(Value::as_object) else {
        return Vec::new();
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
        let mut params: Vec<(String, Value)> = keys
            .into_iter()
            .map(|k| (k.clone(), values[&k].clone()))
            .collect();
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
                    value_as_list(&value)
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
            .map(|(_, v)| value_as_list(v).iter().map(py_str).collect())
            .unwrap_or_default();
        if assets.is_empty() {
            continue;
        }
        if adapt {
            let merged = merge_asset_pipe_options(&assets, |key| {
                params
                    .iter()
                    .position(|(k, _)| k == key)
                    .map(|pos| params.remove(pos).1)
            });
            if let Some(slot) = params.iter_mut().find(|(k, _)| k == "assets") {
                slot.1 = merged;
            }
        }
        let mut qs = Vec::new();
        for (k, v) in &params {
            match v {
                Value::Array(items) => {
                    qs.extend(
                        items
                            .iter()
                            .map(|i| format!("{}={}", quote_plus(k), quote_plus(&py_str(i)))),
                    );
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

/// Parse a Pydantic-style whole-number string (`"3"`, `" 3.0 "`, `"1_0"`) as `i64` without
/// precision loss or saturation.
fn parse_py_int(s: &str) -> Option<i64> {
    if !super::query_params::py_whole(s) {
        return None;
    }
    let whole = s.trim().split('.').next()?;
    whole.replace('_', "").parse().ok()
}

/// A JSON value as pydantic coerces it to an integer: `3`, `3.0`, `"3"`, `" 3.0 "` or `true`.
fn coerce_int(v: &Value) -> Option<i64> {
    // 2^63, the first float past `i64::MAX`.
    const END: f64 = 9_223_372_036_854_775_808.0;
    match v {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.fract() == 0.0 && (-END..END).contains(f))
                .map(|f| f as i64)
        }),
        Value::String(s) => parse_py_int(s),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

/// `[west, south, east, north]` of a 4-element 2D or 6-element 3D bbox of finite numbers.
fn horizontal_bounds(v: &Value) -> Option<[f64; 4]> {
    let n = v
        .as_array()?
        .iter()
        .map(|n| n.as_f64().filter(|n| n.is_finite()))
        .collect::<Option<Vec<f64>>>()?;
    match n[..] {
        [w, s, e, n] | [w, s, _, e, n, _] => Some([w, s, e, n]),
        _ => None,
    }
}

/// The mosaic's own bounds as titiler-pgstac picks them: the search's `bbox`, then
/// `metadata.bounds`.
pub fn mosaic_bounds(search: &Value, metadata: &Value) -> Option<[f64; 4]> {
    search
        .get("bbox")
        .and_then(horizontal_bounds)
        .or_else(|| metadata.get("bounds").and_then(horizontal_bounds))
}

/// Validate a 4-element (2D) or 6-element (3D) WGS84 bounding box.
/// Antimeridian-crossing bboxes (`west > east`) are permitted per STAC/RFC 7946.
fn validate_bbox_coords(coords: &[f64]) -> Result<(), &'static str> {
    if !matches!(coords.len(), 4 | 6) {
        return Err("Value error, Bounding box must have 4 or 6 numbers");
    }
    if coords.iter().any(|n| !n.is_finite()) {
        return Err("Value error, Bounding box values must be finite numbers");
    }
    let (w, s, e, n) = match coords {
        [w, s, e, n] => (*w, *s, *e, *n),
        [w, s, min_z, e, n, max_z] => {
            if min_z > max_z {
                return Err("Value error, Bounding box min elevation must be <= max elevation");
            }
            (*w, *s, *e, *n)
        }
        _ => unreachable!(),
    };
    if !(-180.0..=180.0).contains(&w) || !(-180.0..=180.0).contains(&e) {
        return Err("Value error, Bounding box longitudes must be within [-180, 180]");
    }
    if !(-90.0..=90.0).contains(&s) || !(-90.0..=90.0).contains(&n) || s > n {
        return Err(
            "Value error, Bounding box latitudes must be within [-90, 90] with min_y <= max_y",
        );
    }
    Ok(())
}

/// Check a registered search's `bbox` is 4 or 6 valid finite WGS84 coordinates, writing each as a
/// float: titiler-pgstac does, and pgSTAC hashes `0` and `0.0` differently.
fn check_register_bbox(bbox: &mut Value) -> Result<(), &'static str> {
    let Some(values) = bbox.as_array_mut().filter(|a| matches!(a.len(), 4 | 6)) else {
        return Err("Value error, Bounding box must have 4 or 6 numbers");
    };
    let mut coords = Vec::with_capacity(values.len());
    for value in values.iter_mut() {
        let number = match value {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => super::query_params::py_number(s),
            _ => None,
        };
        let Some(number) = number.filter(|n| n.is_finite()) else {
            return Err("Value error, Bounding box values must be finite numbers");
        };
        coords.push(number);
        *value = json!(number);
    }
    validate_bbox_coords(&coords)
}

const DICTIONARY: &str = "Input should be a valid dictionary";

/// Whether `v` has the STAC query extension's shape: `{property: {operator: value}}`.
fn is_stac_query(v: &Value) -> bool {
    let operators = |ops: &Value| {
        ops.as_object().is_some_and(|ops| {
            ops.keys().all(|op| {
                matches!(
                    op.as_str(),
                    "eq" | "neq"
                        | "lt"
                        | "lte"
                        | "gt"
                        | "gte"
                        | "startsWith"
                        | "endsWith"
                        | "contains"
                        | "in"
                )
            })
        })
    };
    v.as_object().is_some_and(|q| q.values().all(operators))
}

const BAD_QUERY: &str = "Input should be a dictionary of properties to valid STAC query operators";

fn parse_geojson_position(v: &Value) -> Option<[f64; 3]> {
    let coords = v.as_array()?;
    let x = coords.first()?.as_f64().filter(|n| n.is_finite())?;
    let y = coords.get(1)?.as_f64().filter(|n| n.is_finite())?;
    let z = match coords.len() {
        2 => 0.0,
        3 => coords[2].as_f64().filter(|n| n.is_finite())?,
        _ => return None,
    };
    Some([x, y, z])
}

fn is_geojson_line(v: &Value) -> bool {
    v.as_array().is_some_and(|pts| {
        pts.len() >= 2 && pts.iter().all(|p| parse_geojson_position(p).is_some())
    })
}

fn is_geojson_ring(v: &Value) -> bool {
    v.as_array().is_some_and(|pts| {
        pts.len() >= 4
            && pts.iter().all(|p| parse_geojson_position(p).is_some())
            && parse_geojson_position(&pts[0]) == parse_geojson_position(&pts[pts.len() - 1])
    })
}

fn is_geojson_polygon(v: &Value) -> bool {
    v.as_array()
        .is_some_and(|rings| rings.iter().all(is_geojson_ring))
}

fn is_geojson_geometry_depth(v: &Value, remaining: u8) -> bool {
    let Some(ty) = v.get("type").and_then(Value::as_str) else {
        return false;
    };
    match ty {
        "Point" => v
            .get("coordinates")
            .is_some_and(|c| parse_geojson_position(c).is_some()),
        "MultiPoint" => v
            .get("coordinates")
            .and_then(Value::as_array)
            .is_some_and(|pts| pts.iter().all(|p| parse_geojson_position(p).is_some())),
        "LineString" => v.get("coordinates").is_some_and(is_geojson_line),
        "MultiLineString" => v
            .get("coordinates")
            .and_then(Value::as_array)
            .is_some_and(|lines| lines.iter().all(is_geojson_line)),
        "Polygon" => v.get("coordinates").is_some_and(is_geojson_polygon),
        "MultiPolygon" => v
            .get("coordinates")
            .and_then(Value::as_array)
            .is_some_and(|polys| polys.iter().all(is_geojson_polygon)),
        "GeometryCollection" => {
            remaining > 0
                && v.get("geometries")
                    .and_then(Value::as_array)
                    .is_some_and(|gs| {
                        gs.iter()
                            .all(|g| is_geojson_geometry_depth(g, remaining - 1))
                    })
        }
        _ => false,
    }
}

/// Whether `v` is a structurally valid GeoJSON geometry.
fn is_geojson_geometry(v: &Value) -> bool {
    is_geojson_geometry_depth(v, 8)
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
    metadata
        .entry("type".to_string())
        .or_insert_with(|| json!("mosaic"));
    for (key, field) in [
        ("minzoom", "metadata.minzoom"),
        ("maxzoom", "metadata.maxzoom"),
    ] {
        if let Some(value) = metadata.get_mut(key) {
            let zoom = coerce_int(value).ok_or((field, "Input should be a valid integer"))?;
            *value = json!(zoom);
        }
    }

    obj.retain(|_, v| !v.is_null());
    if obj.contains_key("bbox") && obj.contains_key("intersects") {
        return Err((
            "intersects",
            "Value error, intersects and bbox parameters are mutually exclusive",
        ));
    }
    if obj
        .get("filter-lang")
        .is_some_and(|v| v.as_str() != Some("cql2-json"))
    {
        return Err(("filter-lang", "Input should be 'cql2-json'"));
    }
    if let Some(bbox) = obj.get_mut("bbox") {
        check_register_bbox(bbox).map_err(|msg| ("bbox", msg))?;
    }
    for key in ["ids", "collections"] {
        if let Some(list) = obj.get(key)
            && !list
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_string))
        {
            return Err((key, "Input should be a valid list of strings"));
        }
    }
    if obj.get("datetime").is_some_and(|v| !v.is_string()) {
        return Err(("datetime", "Input should be a valid string"));
    }
    if obj.get("filter").is_some_and(|v| !v.is_object()) {
        return Err(("filter", DICTIONARY));
    }
    if obj.get("query").is_some_and(|v| !is_stac_query(v)) {
        return Err(("query", BAD_QUERY));
    }
    if obj
        .get("intersects")
        .is_some_and(|v| !is_geojson_geometry(v))
    {
        return Err(("intersects", "Input should be a valid GeoJSON geometry"));
    }
    if let Some(sortby) = obj.get("sortby") {
        let valid_sort = |sort: &Value| {
            let field_ok = sort
                .get("field")
                .and_then(Value::as_str)
                .is_some_and(|f| !f.trim().is_empty());
            let dir_ok = sort
                .get("direction")
                .and_then(Value::as_str)
                .is_some_and(|d| matches!(d, "asc" | "desc"));
            field_ok && dir_ok
        };
        if !sortby.as_array().is_some_and(|a| a.iter().all(valid_sort)) {
            return Err((
                "sortby",
                "Input should be a list of sorts with a non-empty 'field' and 'direction' ('asc' or 'desc')",
            ));
        }
    }
    obj.insert("filter-lang".into(), json!("cql2-json"));
    Ok((Value::Object(obj), Value::Object(metadata)))
}

/// Returns true for content-negotiation query parameters (`f=...` or `format=html|json`).
pub fn is_doc_negotiation_param(k: &str, v: &str) -> bool {
    k.eq_ignore_ascii_case("f")
        || (k.eq_ignore_ascii_case("format")
            && matches!(v.to_ascii_lowercase().as_str(), "html" | "json"))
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
    format!(
        "'{asset}' is not valid, should be one of [{}]",
        known.join(", ")
    )
}

/// Build a closed WGS84 GeoJSON Polygon from `[west, south, east, north]`.
pub fn bbox_polygon([w, s, e, n]: [f64; 4]) -> Value {
    json!({ "type": "Polygon", "coordinates": [[[w, s], [w, n], [e, n], [e, s], [w, s]]] })
}

/// Build pgSTAC mosaic metadata for a collection document and optional narrowing bbox.
pub fn collection_metadata(id: &str, collection: &Value, bbox: Option<Vec<f64>>) -> Value {
    let mut metadata = serde_json::Map::new();
    metadata.insert("type".into(), json!("mosaic"));
    metadata.insert(
        "name".into(),
        json!(format!("Mosaic for '{id}' Collection")),
    );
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
            let Some(render) = render.as_object() else {
                continue;
            };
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
        && let Some(tms) = cogzilla_tiler::lookup_tms("WebMercatorQuad")
        && let Some(m) = tms.matrix(zu8)
    {
        return tile_matrix_limits_json(m, bounds);
    }
    const EPS: f64 = 1e-11;
    const MAX_LAT: f64 = cogzilla_tiler::WEB_MERCATOR_MAX_LAT;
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
    tile_matrix_limit_json(
        &z.to_string(),
        (min_col, max_col, row(bounds[3]), row(bounds[1] + EPS)),
    )
}

/// Compute `tileMatrixSetLimits` JSON entries for a pgSTAC tileset over `minzoom..=maxzoom`.
pub fn pgstac_tile_matrix_set_limits(
    tms_def: &cogzilla_tiler::TmsDef,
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
        .resolved_matrices()
        .filter_map(|m| {
            let z = m.id.parse::<i64>().ok()?;
            (lo..=hi)
                .contains(&z)
                .then(|| crate::api::ogc_docs::tile_matrix_limits_json(m, bounds))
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
    if let Some(v) = query_value(pairs, "ids").filter(|v| !v.is_empty()) {
        search.insert("ids".into(), json!(v.split(',').collect::<Vec<_>>()));
    }
    if let Some(v) = query_value(pairs, "bbox") {
        let nums: Option<Vec<f64>> = v.split(',').map(|n| n.trim().parse::<f64>().ok()).collect();
        let Some(n) = nums else {
            return Err(ParamError::invalid(
                "query",
                "bbox",
                "Value error, Bounding box must have 4 or 6 numbers",
            ));
        };
        if let Err(msg) = validate_bbox_coords(&n) {
            return Err(ParamError::invalid("query", "bbox", msg));
        }
        search.insert("bbox".into(), json!(n));
        bbox = Some(n);
    }
    if let Some(v) = query_value(pairs, "datetime") {
        let open = |part: &str| matches!(part, "" | "..");
        let dated = |part: &str| {
            looks_like_datetime(part)
                || (!part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()))
        };
        if !v.split('/').all(|part| open(part) || dated(part))
            || v.split('/').all(open)
            || v.split('/').count() > 2
        {
            return Err(ParamError::invalid(
                "query",
                "datetime",
                "Input should be a valid datetime",
            ));
        }
        // The catalog compares UTC instants and treats a date-only upper bound
        // as inclusive through the end of that day. Preserve numeric inputs.
        if let Some((begin, end)) = v.split_once('/')
            && looks_like_datetime(begin)
            && looks_like_datetime(end)
            && cogzilla_tiler::cql2::parse_datetime_param(v).is_err()
        {
            return Err(ParamError::invalid(
                "query",
                "datetime",
                "Invalid datetime range. Begin date after end date.",
            ));
        }
        search.insert("datetime".into(), json!(v));
    }
    if let Some(v) = query_value(pairs, "sortby").filter(|v| !v.is_empty()) {
        let fields = v
            .split(',')
            .map(str::trim)
            .map(|f| {
                let (direction, name) = match f.strip_prefix('-') {
                    Some(name) => ("desc", name),
                    None => ("asc", f.strip_prefix('+').unwrap_or(f)),
                };
                let name = name.trim();
                if name.is_empty() {
                    return Err(ParamError::invalid(
                        "query",
                        "sortby",
                        "String should have at least 1 character",
                    ));
                }
                Ok(json!({ "field": name, "direction": direction }))
            })
            .collect::<Result<Vec<Value>, _>>()?;
        search.insert("sortby".into(), json!(fields));
    }
    if let Some(v) = query_value(pairs, "query") {
        let parsed: Value = serde_json::from_str(v)
            .map_err(|_| ParamError::invalid("query", "query", "Input should be valid JSON"))?;
        if !is_stac_query(&parsed) {
            return Err(ParamError::invalid("query", "query", BAD_QUERY));
        }
        search.insert("query".into(), parsed);
    }
    let filter_lang = query_value(pairs, "filter-lang").unwrap_or("cql2-text");
    if !matches!(filter_lang, "cql2-text" | "cql2-json") {
        return Err(ParamError::invalid(
            "query",
            "filter-lang",
            "Input should be 'cql2-text' or 'cql2-json'",
        ));
    }
    if let Some(v) = query_value(pairs, "filter") {
        let parsed: Value = if filter_lang == "cql2-json" {
            serde_json::from_str(v)
                .map_err(|_| ParamError::invalid("query", "filter", "Input should be valid JSON"))?
        } else if v.starts_with('{') {
            let given: Value = serde_json::from_str(v).map_err(|e| {
                ParamError::invalid("query", "filter", format!("invalid CQL2 JSON filter: {e}"))
            })?;
            cql2_json_to_json(&given).map_err(|e| {
                ParamError::invalid("query", "filter", format!("invalid CQL2 JSON filter: {e}"))
            })?
        } else {
            cql2_text_to_json(v).map_err(|e| {
                ParamError::invalid("query", "filter", format!("invalid CQL2 text filter: {e}"))
            })?
        };
        if !parsed.is_object() {
            return Err(ParamError::invalid("query", "filter", DICTIONARY));
        }
        search.insert("filter".into(), parsed);
    }
    Ok((
        Value::Object(search),
        collection_metadata(id, collection, bbox),
    ))
}

/// Zoom range and bounds of a mosaic. Zooms come from the query string, then `metadata`; bounds
/// from [`mosaic_bounds`]. Both fall back to WebMercatorQuad defaults.
pub fn mosaic_extent(
    search: &Value,
    metadata: &Value,
    pairs: &[(String, String)],
) -> Result<(i64, i64, [f64; 4]), super::query_params::ParamError> {
    use super::query_params::{ParamError, query_value};
    let zoom = |name: &'static str| -> Result<Option<i64>, ParamError> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => parse_py_int(v).map(Some).ok_or_else(|| {
                ParamError::invalid("query", name, "Input should be a valid integer")
            }),
        }
    };
    let meta_i64 = |k: &str| metadata.get(k).and_then(coerce_int);
    let minzoom = zoom("minzoom")?
        .or_else(|| meta_i64("minzoom"))
        .unwrap_or(0);
    let maxzoom = zoom("maxzoom")?
        .or_else(|| meta_i64("maxzoom"))
        .unwrap_or(24);
    let bounds = mosaic_bounds(search, metadata).unwrap_or([
        -180.0,
        -cogzilla_tiler::WEB_MERCATOR_MAX_LAT,
        180.0,
        cogzilla_tiler::WEB_MERCATOR_MAX_LAT,
    ]);
    Ok((minzoom, maxzoom, bounds))
}

#[cfg(test)]
mod tests;
