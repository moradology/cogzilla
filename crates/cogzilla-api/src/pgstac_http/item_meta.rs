//! Pure STAC item metadata, renders, projection grid, and OpenAPI route definitions for pgSTAC.

use serde_json::{Value, json};

use super::search_meta::{merge_asset_pipe_options, py_str, py_truthy, quote_plus, value_as_list};
use cogzilla_pgstac::jsonb_key_order;

/// The asset media types rio-tiler reads by default. An asset with no type is taken too.
pub const READABLE_ASSET_TYPES: [&str; 12] = [
    "image/tiff; application=geotiff",
    "image/tiff; application=geotiff; profile=cloud-optimized",
    "image/tiff; profile=cloud-optimized; application=geotiff",
    "image/vnd.stac.geotiff; cloud-optimized=true",
    "image/tiff",
    "image/x.geotiff",
    "image/jp2",
    "application/x-hdf5",
    "application/x-hdf",
    "application/vnd+zarr",
    "application/x-netcdf",
    "application/netcdf",
];

/// The asset names titiler-pgstac offers for an item, in jsonb key order.
pub fn readable_assets(item: &Value) -> Vec<String> {
    let Some(assets) = item.get("assets").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut names: Vec<String> = assets
        .iter()
        .filter(|(_, a)| match a.get("type").and_then(Value::as_str) {
            Some(t) if !t.is_empty() => READABLE_ASSET_TYPES.contains(&t),
            _ => true,
        })
        .map(|(k, _)| k.clone())
        .collect();
    jsonb_key_order(&mut names);
    names
}

/// Python's `urlencode(obj, doseq=True)` over a JSON object, keys in jsonb order.
pub fn urlencode_doseq(obj: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    jsonb_key_order(&mut keys);
    let mut out = Vec::new();
    for k in keys {
        match &obj[&k] {
            Value::Array(items) => {
                out.extend(
                    items
                        .iter()
                        .map(|i| format!("{}={}", quote_plus(&k), quote_plus(&py_str(i)))),
                );
            }
            other => out.push(format!("{}={}", quote_plus(&k), quote_plus(&py_str(other)))),
        }
    }
    out.join("&")
}

/// One of an item's STAC renders, the way TiTiler presents it.
#[derive(Debug, Clone)]
pub struct ItemRender {
    pub name: String,
    pub params: serde_json::Map<String, Value>,
    pub valid: bool,
}

/// The renders in an item's properties, in jsonb key order.
pub fn item_renders(item: &Value) -> Vec<ItemRender> {
    let Some(renders) = item
        .pointer("/properties/renders")
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    let mut names: Vec<String> = renders.keys().cloned().collect();
    jsonb_key_order(&mut names);
    let mut out = Vec::new();
    for name in names {
        let Some(render) = renders[&name].as_object() else {
            continue;
        };
        let mut params = render.clone();
        let assets: Vec<String> = match params.get("assets") {
            Some(v) if py_truthy(v) => value_as_list(v).iter().map(py_str).collect(),
            _ => Vec::new(),
        };
        if !assets.is_empty() {
            let merged = merge_asset_pipe_options(&assets, |key| params.remove(key));
            params.insert("assets".into(), merged);
        }
        out.push(ItemRender {
            name,
            params,
            valid: !assets.is_empty(),
        });
    }
    out
}

/// A render as `GET {base}/renders/{id}` returns it.
pub fn item_render_json(host: &str, base: &str, item_id: &str, render: &ItemRender) -> Value {
    let url = format!("url={}", quote_plus(&format!("<Item id={item_id}>")));
    let mut links = vec![json!({
        "href": format!("{host}{base}/renders/{}?{url}", render.name),
        "rel": "self",
        "type": "application/json",
        "title": format!("STAC Renders metadata for {}", render.name)
    })];
    if render.valid {
        let qs = urlencode_doseq(&render.params);
        links.push(json!({
            "href": format!("{host}{base}/%7BtileMatrixSetId%7D/tilejson.json?{url}&{qs}"),
            "rel": "tilesets-map",
            "templated": true,
            "title": format!("tilejson file for {}", render.name)
        }));
        links.push(json!({
            "href": format!("{host}{base}/WMTSCapabilities.xml?{url}&{qs}"),
            "rel": "tilesets-map",
            "templated": true,
            "title": format!("WMTS service for {}", render.name)
        }));
    }
    json!({ "valid": render.valid, "params": render.params, "links": links })
}

/// A raster grid in its own coordinate system: `[west, south, east, north]` and its size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjGrid {
    pub bounds: [f64; 4],
    pub width: f64,
    pub height: f64,
}

/// `proj:code`/`proj:epsg` of an item's properties or of one asset, as one comparable string.
pub fn proj_crs_string(obj: &Value) -> Option<String> {
    if let Some(code) = obj.get("proj:code").and_then(Value::as_str) {
        return Some(code.to_string());
    }
    obj.get("proj:epsg")
        .and_then(Value::as_i64)
        .map(|e| format!("EPSG:{e}"))
}

pub fn proj_grid_of(obj: &Value) -> Option<ProjGrid> {
    let t: Vec<f64> = obj
        .get("proj:transform")?
        .as_array()?
        .iter()
        .map(Value::as_f64)
        .collect::<Option<_>>()?;
    let shape: Vec<f64> = obj
        .get("proj:shape")?
        .as_array()?
        .iter()
        .map(Value::as_f64)
        .collect::<Option<_>>()?;
    if t.len() < 6 || shape.len() != 2 || t[0] == 0.0 || t[4] == 0.0 {
        return None;
    }
    let (height, width) = (shape[0], shape[1]);
    let (x0, y0) = (t[2], t[5]);
    let (x1, y1) = (x0 + t[0] * width, y0 + t[4] * height);
    Some(ProjGrid {
        bounds: [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)],
        width,
        height,
    })
}

/// The grid rio-tiler gives an item: the union of its assets' grids at the finest asset's resolution.
pub fn item_proj_grid(item: &Value, readable: &[String]) -> Option<ProjGrid> {
    let props = item.get("properties")?;
    let item_crs = proj_crs_string(props);
    let mut grids: Vec<(ProjGrid, f64, f64)> = Vec::new();
    let mut crs_strings: Vec<String> = item_crs.iter().cloned().collect();
    for name in readable {
        let asset = &item["assets"][name];
        if let (Some(grid), Some(t)) = (proj_grid_of(asset), asset.get("proj:transform")) {
            crs_strings.push(proj_crs_string(asset).or_else(|| item_crs.clone())?);
            let xres = t[0].as_f64().unwrap_or(0.0);
            let yres = t[4].as_f64().unwrap_or(0.0);
            grids.push((grid, xres, yres));
        }
    }
    if !grids.is_empty() && crs_strings.iter().all(|c| c == &crs_strings[0]) {
        let fold = |i: usize, f: fn(f64, f64) -> f64, init: f64| {
            grids
                .iter()
                .fold(init, |acc, (g, _, _)| f(acc, g.bounds[i]))
        };
        let bounds = [
            fold(0, f64::min, f64::INFINITY),
            fold(1, f64::min, f64::INFINITY),
            fold(2, f64::max, f64::NEG_INFINITY),
            fold(3, f64::max, f64::NEG_INFINITY),
        ];
        let (_, xres, yres) = grids.iter().copied().min_by(|a, b| {
            (a.1.abs(), a.2.abs())
                .partial_cmp(&(b.1.abs(), b.2.abs()))
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        let height = ((bounds[3] - bounds[1]) / yres).floor().abs();
        let width = ((bounds[2] - bounds[0]) / xres).floor().abs();
        return Some(ProjGrid {
            bounds,
            width,
            height,
        });
    }
    item_crs.as_ref()?;
    proj_grid_of(props)
}

/// Twenty-one points along each edge of a box.
pub fn edge_points(b: [f64; 4]) -> Vec<(f64, f64)> {
    let mut pts = Vec::with_capacity(84);
    for i in 0..=20 {
        let f = i as f64 / 20.0;
        let (x, y) = (b[0] + f * (b[2] - b[0]), b[1] + f * (b[3] - b[1]));
        pts.extend([(x, b[3]), (x, b[1]), (b[0], y), (b[2], y)]);
    }
    pts
}

/// The pgSTAC routes: path, method and summary.
pub const OPENAPI_ROUTES: [(&str, &str, &str); 65] = [
    ("/searches/list", "get", "List registered pgSTAC searches"),
    (
        "/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}",
        "get",
        "Render pgSTAC search mosaic tile, format from the pixels",
    ),
    (
        "/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
        "get",
        "Image of a pgSTAC search mosaic over a bounding box, at a size",
    ),
    (
        "/searches/{search_id}/feature",
        "post",
        "Image of a pgSTAC search mosaic clipped to a GeoJSON feature, format from the pixels",
    ),
    (
        "/searches/{search_id}/feature/{width}x{height}.{format}",
        "post",
        "Image of a pgSTAC search mosaic clipped to a GeoJSON feature, at a size",
    ),
    (
        "/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}",
        "get",
        "Render pgSTAC collection mosaic tile, format from the pixels",
    ),
    (
        "/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
        "get",
        "Image of a pgSTAC collection mosaic over a bounding box, at a size",
    ),
    (
        "/collections/{collection_id}/feature",
        "post",
        "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature, format from the pixels",
    ),
    (
        "/collections/{collection_id}/feature/{width}x{height}.{format}",
        "post",
        "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature, at a size",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/statistics",
        "post",
        "pgSTAC item statistics under GeoJSON features",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}",
        "get",
        "Render pgSTAC item tile, format from the pixels",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/preview",
        "get",
        "pgSTAC item preview, format from the pixels",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/preview/{width}x{height}.{format}",
        "get",
        "pgSTAC item preview, at a size",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
        "get",
        "pgSTAC item image for a bounding box, at a size",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/feature",
        "post",
        "pgSTAC item image for a GeoJSON feature, format from the pixels",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/feature/{width}x{height}.{format}",
        "post",
        "pgSTAC item image for a GeoJSON feature, at a size",
    ),
    (
        "/searches/{search_id}/statistics",
        "post",
        "Statistics of a pgSTAC search mosaic under GeoJSON features",
    ),
    (
        "/collections/{collection_id}/statistics",
        "post",
        "Statistics of a pgSTAC collection mosaic under GeoJSON features",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/renders/{render_id}",
        "get",
        "One of a pgSTAC item's renders",
    ),
    (
        "/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}",
        "get",
        "Image of a pgSTAC search mosaic over a bounding box",
    ),
    (
        "/searches/{search_id}/feature.{format}",
        "post",
        "Image of a pgSTAC search mosaic clipped to a GeoJSON feature",
    ),
    (
        "/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}",
        "get",
        "Image of a pgSTAC collection mosaic over a bounding box",
    ),
    (
        "/collections/{collection_id}/feature.{format}",
        "post",
        "Image of a pgSTAC collection mosaic clipped to a GeoJSON feature",
    ),
    (
        "/searches/{search_id}/point/{lon},{lat}",
        "get",
        "Values of the items under a point",
    ),
    (
        "/collections/{collection_id}/point/{lon},{lat}",
        "get",
        "Values of the items under a point",
    ),
    (
        "/searches/{search_id}/WMTSCapabilities.xml",
        "get",
        "pgSTAC search WMTS capabilities",
    ),
    (
        "/collections/{collection_id}/WMTSCapabilities.xml",
        "get",
        "pgSTAC collection WMTS capabilities",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/WMTSCapabilities.xml",
        "get",
        "pgSTAC item WMTS capabilities",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/assets",
        "get",
        "Assets of a pgSTAC item",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/info",
        "get",
        "pgSTAC item asset metadata",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/info.geojson",
        "get",
        "pgSTAC item asset metadata as GeoJSON",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/statistics",
        "get",
        "pgSTAC item statistics",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/asset_statistics",
        "get",
        "pgSTAC item per-asset statistics",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/tiles",
        "get",
        "pgSTAC item tilesets",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}",
        "get",
        "pgSTAC item tileset description",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}",
        "get",
        "Render pgSTAC item tile",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/{tileMatrixSetId}/tilejson.json",
        "get",
        "pgSTAC item TileJSON 3.0",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/{tileMatrixSetId}/map.html",
        "get",
        "pgSTAC item map viewer",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/point/{lon},{lat}",
        "get",
        "pgSTAC item values at a point",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/preview.{format}",
        "get",
        "pgSTAC item preview",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/bbox/{minx},{miny},{maxx},{maxy}.{format}",
        "get",
        "pgSTAC item image for a bounding box",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/feature.{format}",
        "post",
        "pgSTAC item image for a GeoJSON feature",
    ),
    (
        "/collections/{collection_id}/items/{item_id}/renders",
        "get",
        "pgSTAC item renders",
    ),
    ("/searches/register", "post", "Register a pgSTAC search"),
    ("/searches/", "get", "List registered pgSTAC searches"),
    (
        "/searches/{search_id}/info",
        "get",
        "pgSTAC search metadata",
    ),
    (
        "/searches/{search_id}/{tileMatrixSetId}/tilejson.json",
        "get",
        "pgSTAC search TileJSON 3.0",
    ),
    (
        "/searches/{search_id}/{tileMatrixSetId}/map.html",
        "get",
        "pgSTAC search map viewer",
    ),
    (
        "/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}",
        "get",
        "Render pgSTAC search mosaic tile",
    ),
    (
        "/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}/assets",
        "get",
        "Items covering a tile",
    ),
    (
        "/searches/{search_id}/tiles",
        "get",
        "pgSTAC search tilesets",
    ),
    (
        "/searches/{search_id}/tiles/{tileMatrixSetId}",
        "get",
        "pgSTAC search tileset description",
    ),
    (
        "/searches/{search_id}/bbox/{minx},{miny},{maxx},{maxy}/assets",
        "get",
        "Items intersecting a bounding box",
    ),
    (
        "/searches/{search_id}/point/{lon},{lat}/assets",
        "get",
        "Items covering a point",
    ),
    (
        "/collections/{collection_id}/info",
        "get",
        "pgSTAC collection mosaic metadata",
    ),
    (
        "/collections/{collection_id}/{tileMatrixSetId}/tilejson.json",
        "get",
        "pgSTAC collection TileJSON 3.0",
    ),
    (
        "/collections/{collection_id}/{tileMatrixSetId}/map.html",
        "get",
        "pgSTAC collection map viewer",
    ),
    (
        "/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}",
        "get",
        "Render pgSTAC collection mosaic tile",
    ),
    (
        "/collections/{collection_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}/assets",
        "get",
        "Items covering a tile",
    ),
    (
        "/collections/{collection_id}/tiles",
        "get",
        "pgSTAC collection tilesets",
    ),
    (
        "/collections/{collection_id}/tiles/{tileMatrixSetId}",
        "get",
        "pgSTAC collection tileset description",
    ),
    (
        "/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}/assets",
        "get",
        "Items intersecting a bounding box",
    ),
    (
        "/collections/{collection_id}/point/{lon},{lat}/assets",
        "get",
        "Items covering a point",
    ),
    (
        "/searches/{search_id}/wms",
        "get",
        "pgSTAC search OGC WMS 1.1.1 / 1.3.0 (GetCapabilities, GetMap & GetFeatureInfo)",
    ),
    (
        "/collections/{collection_id}/wms",
        "get",
        "pgSTAC collection OGC WMS 1.1.1 / 1.3.0 (GetCapabilities, GetMap & GetFeatureInfo)",
    ),
];

/// The parameters the shared parser checks that FastAPI validates on titiler-pgstac's routes.
pub const CHECKED_PARAMS: [&str; 11] = [
    "coord_crs",
    "dst_crs",
    "crs",
    "max_size",
    "width",
    "height",
    "nodata",
    "unscale",
    "return_mask",
    "buffer",
    "padding",
];

/// Whether an `assets` option may be band math (`red|expression=b1*2`).
pub fn asset_math_asked(pairs: &[(String, String)]) -> bool {
    pairs.iter().any(|(k, v)| {
        k == "assets"
            && v.split('|')
                .skip(1)
                .any(|opt| opt.starts_with("expression="))
    })
}

/// Whether `rest` is an item preview route (`preview`, `preview.*`, `preview/...`).
pub fn item_preview_route(rest: &[&str]) -> bool {
    match rest {
        ["preview", ..] => true,
        [one] => one.starts_with("preview."),
        _ => false,
    }
}

/// Whether a mosaic route applies `algorithm`.
pub fn applies_algorithm(rest: &[&str]) -> bool {
    match rest {
        [.., "assets"] => false,
        ["tiles", ..]
        | [_, "tilejson.json" | "map.html"]
        | ["WMTSCapabilities.xml"]
        | ["bbox", ..]
        | ["statistics"] => true,
        [one, ..] => *one == "feature" || one.starts_with("feature."),
        _ => false,
    }
}

/// Whether an item's route applies `algorithm`.
pub fn item_applies_algorithm(rest: &[&str]) -> bool {
    match rest {
        ["preview" | "statistics", ..] => true,
        [one] if one.starts_with("preview.") => true,
        _ => applies_algorithm(rest),
    }
}

/// The methods an item's routes take, by path shape: `Some((get, post))`.
pub fn item_route_methods(rest: &[&str]) -> Option<(bool, bool)> {
    match rest {
        ["statistics"] => Some((true, true)),
        [first, ..] if *first == "feature" || first.starts_with("feature.") => Some((false, true)),
        [
            "info"
            | "info.geojson"
            | "assets"
            | "asset_statistics"
            | "renders"
            | "WMTSCapabilities.xml"
            | "preview"
            | "tiles",
        ] => Some((true, false)),
        [one] if one.starts_with("preview.") => Some((true, false)),
        [_, "tilejson.json" | "map.html"]
        | ["preview" | "renders" | "tiles" | "point" | "bbox", _] => Some((true, false)),
        ["tiles", _, _, _, _] | ["bbox", _, _] => Some((true, false)),
        _ => None,
    }
}

/// Whether an item's route reads `name` (one of [`CHECKED_PARAMS`] or `algorithm*`).
pub fn item_route_reads(is_post: bool, rest: &[&str], name: &str) -> bool {
    if matches!(name, "algorithm" | "algorithm_params") {
        return item_applies_algorithm(rest);
    }
    const TILE: [&str; 5] = ["nodata", "unscale", "return_mask", "buffer", "padding"];
    const PICTURE: [&str; 8] = [
        "coord_crs",
        "dst_crs",
        "max_size",
        "width",
        "height",
        "nodata",
        "unscale",
        "return_mask",
    ];
    let reads = |list: &[&str]| list.contains(&name);
    let sized = |list: &[&str]| reads(list) && !matches!(name, "width" | "height");
    let named = |seg: &str, route: &str| {
        seg == route
            || seg
                .strip_prefix(route)
                .is_some_and(|ext| ext.starts_with('.'))
    };
    match rest {
        ["tiles", _, _, _, _] | [_, "tilejson.json" | "map.html"] => reads(&TILE),
        ["point", _] => matches!(name, "coord_crs" | "nodata" | "unscale"),
        ["bbox", _, _] | ["feature", _] => sized(&PICTURE),
        ["bbox", _] => reads(&PICTURE),
        [one] if named(one, "feature") => reads(&PICTURE),
        ["preview", _] => sized(&PICTURE[1..]),
        [one] if named(one, "preview") => reads(&PICTURE[1..]),
        ["statistics"] if is_post => matches!(
            name,
            "coord_crs" | "dst_crs" | "max_size" | "width" | "height" | "nodata" | "unscale"
        ),
        ["statistics" | "asset_statistics"] => {
            matches!(name, "max_size" | "width" | "height" | "nodata" | "unscale")
        }
        _ => false,
    }
}

/// Routes of the item family that titiler-pgstac refuses without `assets`.
pub fn item_route_needs_assets(rest: &[&str]) -> bool {
    match rest {
        ["info" | "info.geojson" | "statistics" | "asset_statistics"] => true,
        ["point", _] | ["bbox", ..] | ["tiles", _, _, _, _] => true,
        [_, "tilejson.json" | "map.html"] => true,
        [first, ..] => {
            *first == "preview"
                || first.starts_with("preview.")
                || *first == "feature"
                || first.starts_with("feature.")
        }
        [] => false,
    }
}

/// Strip search-only query parameters (`pixel_selection`, `items_limit`, etc.) from an item query.
pub fn without_search_options(raw_query: &str, key_norm: impl Fn(&str) -> String) -> String {
    let algorithm = raw_query.split('&').any(|part| {
        part.split_once('=')
            .is_some_and(|(k, _)| key_norm(k) == "algorithm")
    });
    raw_query
        .split('&')
        .filter(|part| {
            let name = key_norm(part.split('=').next().unwrap_or(part));
            !matches!(
                name.as_str(),
                "pixel_selection"
                    | "items_limit"
                    | "scan_limit"
                    | "time_limit"
                    | "exitwhenfull"
                    | "skipcovered"
            ) && (algorithm || name != "algorithm_params")
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// Extract the `rel == "self"` link href from a STAC item JSON document, or `""`.
pub fn item_self_href(doc: &Value) -> &str {
    doc.get("links")
        .and_then(Value::as_array)
        .and_then(|links| links.iter().find(|l| l["rel"] == "self"))
        .and_then(|l| l["href"].as_str())
        .unwrap_or("")
}

/// Build a [`cogzilla_pgstac::MosaicItem`] from a STAC item JSON document and its readable asset list.
pub fn item_mosaic_item(
    collection: &str,
    item_id: &str,
    doc: &Value,
    readable: &[String],
    self_href: &str,
) -> cogzilla_pgstac::MosaicItem {
    let assets: std::collections::BTreeMap<String, Value> = doc["assets"]
        .as_object()
        .map(|a| {
            a.iter()
                .filter(|(name, _)| readable.contains(name))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();
    let bbox = doc["bbox"].as_array().and_then(|b| match b.len() {
        4 => Some([
            b[0].as_f64()?,
            b[1].as_f64()?,
            b[2].as_f64()?,
            b[3].as_f64()?,
        ]),
        6 => Some([
            b[0].as_f64()?,
            b[1].as_f64()?,
            b[3].as_f64()?,
            b[4].as_f64()?,
        ]),
        _ => None,
    });
    cogzilla_pgstac::MosaicItem {
        id: item_id.to_string(),
        collection: Some(collection.to_string()),
        bbox,
        assets,
        self_href: (!self_href.is_empty()).then(|| self_href.to_string()),
    }
}

/// Build the JSON body for `GET /collections/{c}/items/{i}/renders`.
pub fn item_renders_list_doc(host: &str, base: &str, item_id: &str, doc: &Value) -> Value {
    let renders: serde_json::Map<String, Value> = item_renders(doc)
        .iter()
        .map(|r| (r.name.clone(), item_render_json(host, base, item_id, r)))
        .collect();
    json!({
        "renders": renders,
        "links": [{
            "href": format!("{host}{base}/renders"),
            "rel": "self",
            "type": "application/json",
            "title": "List STAC Renders metadata"
        }]
    })
}

/// Validate `asset_bidx` entries on `/collections/{c}/items/{i}/...`:
/// syntax errors and unknown asset names (not in explicit `assets` when provided, or not in
/// `readable` when `assets` is omitted) are rejected with HTTP 400 (`ParamError::BadRequest`).
pub fn validate_item_asset_bidx(
    pairs: &[(String, String)],
    readable: &[String],
) -> Result<(), super::query_params::ParamError> {
    use super::query_params::{
        ParamError, asset_entries, parse_asset_bidx_entries, validate_explicit_asset_bidx,
    };
    let by_name = parse_asset_bidx_entries(pairs)?;
    if by_name.is_empty() {
        return Ok(());
    }
    let explicit_names: Vec<_> = asset_entries(pairs)
        .map(|entry| entry.split_once('|').map_or(entry, |(name, _)| name))
        .collect();
    if !explicit_names.is_empty() {
        return validate_explicit_asset_bidx(&by_name, explicit_names.iter().copied());
    }
    for (name, _) in &by_name {
        if !readable.iter().any(|r| r == name) {
            return Err(ParamError::BadRequest(format!(
                "asset_bidx references unknown asset '{name}'"
            )));
        }
    }
    Ok(())
}

/// Validate that `assets` is non-empty and every requested asset is in `readable`.
pub fn validate_item_readable_assets(
    assets: &[String],
    readable: &[String],
) -> Result<(), super::query_params::ParamError> {
    if assets.is_empty() {
        return Err(super::query_params::ParamError::Missing("assets"));
    }
    for asset in assets {
        let name = asset.split('|').next().unwrap_or(asset);
        if !readable.iter().any(|r| r == name) {
            let known: Vec<String> = readable.iter().map(|r| format!("'{r}'")).collect();
            return Err(super::query_params::ParamError::NotFoundMsg(format!(
                "'{name}' is not valid, should be one of [{}]",
                known.join(", ")
            )));
        }
    }
    Ok(())
}

/// Strip search-only options and parameters this item route ignores before delegating to mosaic routes.
pub fn filter_item_search_query(
    raw_query: &str,
    is_post: bool,
    rest: &[&str],
    key_norm: impl Fn(&str) -> String,
) -> String {
    let query = without_search_options(raw_query, &key_norm);
    query
        .split('&')
        .filter(|part| {
            let name = key_norm(part.split('=').next().unwrap_or(part));
            let name = name.as_str();
            !CHECKED_PARAMS.contains(&name) || item_route_reads(is_post, rest, name)
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// Parse `preview/{w}x{h}.{ext}` when one or both dimensions are zero (delegating to query dims).
pub fn parse_preview_zero_dims(
    rest: &[&str],
    max_part_side: u32,
) -> Option<(Option<u32>, Option<u32>, String)> {
    let ["preview", dims] = rest else { return None };
    let (sides, ext) = dims.split_once('.')?;
    let (w, h) = sides.split_once('x')?;
    let (w, h) = (w.parse::<u32>().ok()?, h.parse::<u32>().ok()?);
    if (w != 0 && h != 0) || w > max_part_side || h > max_part_side {
        return None;
    }
    Some((
        (w != 0).then_some(w),
        (h != 0).then_some(h),
        format!("preview.{ext}"),
    ))
}

/// Parse `content-bbox` and `content-crs` header strings for titiler-pgstac respelling.
pub fn parse_respelled_headers(bbox: &str, crs: &str) -> Option<([f64; 4], u16)> {
    let epsg = if crs.contains("OGC/0/CRS84") || crs.contains("EPSG/0/4326") {
        4326
    } else {
        let rest = crs.split("EPSG/0/").nth(1)?;
        rest.trim_end_matches(['>', ' ']).parse::<u16>().ok()?
    };
    let numbers: Vec<f64> = bbox
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    match numbers[..] {
        [w, s, e, n] => Some(([w, s, e, n], epsg)),
        _ => None,
    }
}

/// Parsed item asset band selections: `(asset_bidx_by_name, top_level_bidx)`.
pub type ItemAssetOptions = (Vec<(String, Vec<u16>)>, Vec<u16>);

/// Parse per-asset `|bidx=` / `|expression=` options for `/collections/{c}/items/{i}/...`.
pub fn check_item_asset_options(
    rest: &[&str],
    pairs: &[(String, String)],
) -> Result<Option<ItemAssetOptions>, super::query_params::ParamError> {
    use super::query_params::{ParamError, parse_assets_only_raw};
    if item_preview_route(rest) || matches!(rest, ["statistics"]) {
        return Ok(None);
    }
    let mut specs = parse_assets_only_raw(pairs)?;
    let mut dropped = false;
    if let Some((name, _, _)) = specs.iter().find(|(_, _, expr)| expr.is_some()) {
        if !matches!(rest, ["point", _]) {
            return Err(ParamError::BadRequest(format!(
                "assets={name}|expression= is not supported on this item route yet; use `expression`"
            )));
        }
        for (_, indexes, _expr) in specs.iter_mut().filter(|(_, _, expr)| expr.is_some()) {
            dropped |= indexes.take().is_some();
        }
    }
    if !dropped && specs.iter().all(|(_, indexes, _)| indexes.is_none()) {
        return Ok(None);
    }
    let by_asset = matches!(
        rest,
        ["info" | "info.geojson" | "asset_statistics"] | ["point", _]
    );
    if specs.len() > 1 && !by_asset {
        return Err(ParamError::BadRequest(
            "`|bidx=` on several assets is not supported on this item route yet".into(),
        ));
    }
    let own: Vec<u16> = pairs
        .iter()
        .filter(|(k, _)| k == "bidx")
        .flat_map(|(_, v)| v.split(','))
        .filter_map(|b| b.trim().parse().ok())
        .collect();
    Ok(Some((
        specs
            .into_iter()
            .filter_map(|(name, indexes, _)| indexes.map(|i| (name, i)))
            .collect(),
        own,
    )))
}

/// Mutate a `/stac` JSON response in-place to match titiler-pgstac's item response shapes.
pub fn fixup_item_json_doc<E>(
    sub: &[&str],
    extent: Option<([f64; 4], i64, i64)>,
    pairs: &[(String, String)],
    doc: &mut Value,
    apply_point_math: impl FnOnce(&mut Value, &[(String, String)]) -> Result<(), E>,
    apply_point_expr: impl FnOnce(
        &str,
        &[Value],
        &[String],
    ) -> Result<(Vec<Value>, Vec<String>, Vec<String>), E>,
) -> Result<(), E> {
    let strip = |assets: Option<&mut serde_json::Map<String, Value>>| {
        for info in assets.into_iter().flat_map(|m| m.values_mut()) {
            if let Some(info) = info.as_object_mut() {
                for key in ["minzoom", "maxzoom", "wgs84_bounds"] {
                    info.remove(key);
                }
            }
        }
    };
    match sub {
        ["info"] => strip(doc.as_object_mut()),
        ["info.geojson"] => {
            strip(doc.get_mut("properties").and_then(Value::as_object_mut));
            if let Some(([w, s, e, n], _, _)) = extent {
                doc["bbox"] = json!([w, s, e, n]);
                doc["geometry"] = json!({
                    "type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
                });
            }
        }
        ["point", _] => {
            if let Some(names) = doc.get_mut("band_names").and_then(Value::as_array_mut) {
                for (i, name) in names.iter_mut().enumerate() {
                    *name = json!(format!("b{}", i + 1));
                }
            }
            apply_point_math(doc, pairs)?;
            if let Some(expression) = super::query_params::request_expression(pairs) {
                let values = doc["values"].as_array().cloned().unwrap_or_default();
                let descriptions: Vec<String> = doc["band_descriptions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|d| d.as_str().map(str::to_string))
                    .collect();
                let (values, names, described) =
                    apply_point_expr(expression, &values, &descriptions)?;
                doc["values"] = json!(values);
                doc["band_names"] = json!(names);
                doc["band_descriptions"] = json!(described);
            }
        }
        [_, "tilejson.json"] => {
            if let Some((wgs84, minzoom, maxzoom)) = extent {
                doc["bounds"] = json!(wgs84);
                if super::query_params::query_value(pairs, "minzoom").is_none() {
                    doc["minzoom"] = json!(minzoom);
                }
                if super::query_params::query_value(pairs, "maxzoom").is_none() {
                    doc["maxzoom"] = json!(maxzoom);
                }
                let minzoom_val = doc["minzoom"].clone();
                doc["center"] = json!([
                    (wgs84[0] + wgs84[2]) / 2.0,
                    (wgs84[1] + wgs84[3]) / 2.0,
                    minzoom_val
                ]);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Check whether an item request should be delegated to the search mosaic routes (array output,
/// asset math, or per-asset band selection across multiple assets).
pub fn is_item_picture_by_asset(
    rest: &[&str],
    pairs: &[(String, String)],
    has_bbox_ext: impl Fn(&str) -> bool,
    has_wxh_ext: impl Fn(&str) -> bool,
) -> bool {
    let picture = match rest {
        ["tiles", "WebMercatorQuad", _, _, _] => true,
        ["bbox", seg] => has_bbox_ext(seg),
        ["bbox", _, dims]
            if matches!(
                super::query_params::parse_path_size(dims, pairs),
                Ok(((_, _, _, false), Some(_)))
            ) =>
        {
            return true;
        }
        ["bbox", _, dims] => has_wxh_ext(dims),
        _ => false,
    };
    if !picture {
        return false;
    }
    let format = rest
        .last()
        .and_then(|last| last.rsplit_once('.'))
        .map(|(_, ext)| ext)
        .filter(|ext| !ext.contains(','))
        .or_else(|| {
            super::query_params::query_value(pairs, "format")
                .or_else(|| super::query_params::query_value(pairs, "f"))
        });
    if matches!(format, Some("npy" | "tif" | "tiff")) {
        return true;
    }
    let Ok(specs) = super::query_params::parse_assets_only_raw(pairs) else {
        return false;
    };
    specs.iter().any(|(_, _, expr)| expr.is_some())
        || (specs.len() > 1 && specs.iter().any(|(_, idx, _)| idx.is_some()))
}

#[cfg(test)]
mod tests;
