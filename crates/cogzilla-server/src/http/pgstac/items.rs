use super::*;

/// Each asset's own band indexes, as the shared query holds them.
pub(in crate::http) type AssetBidx = Vec<(String, Vec<u16>)>;

/// The asset options of an item request, as the `/stac` handlers take them. The shared
/// parser adds every asset's `|bidx=` to one list, which is right for one asset and reads
/// the wrong bands for several; here each asset keeps its own. Band math on one asset is
/// not something those handlers do. A tile or a box with it never gets here: the search
/// routes draw those (`item_picture_by_asset`). A point reads every band of such an asset
/// and works it out afterwards (`item_fixup`); a preview is not planned here, but stacked
/// entry by entry as rio-tiler stacks an item (`expand_stac_asset_bidx`); the statistics read it as one
/// expression over the stacked bands (`item_asset_math`). On what is left, an image over a
/// posted shape or the info, it is refused, not left out.
///
/// Returns each asset's bands and the request's own `bidx`, or `None` when no asset has
/// options. Only the info, statistics and point handlers read bands asset by asset; on
/// the others several assets with bands of their own are refused too.
pub(in crate::http) fn item_asset_options(rest: &[&str], raw_query: &str) -> Result<Option<(AssetBidx, Vec<u16>)>, Resp> {
    // A preview and the statistics read each entry's own options as the shared parser
    // records them, and stack the assets (`expand_stac_asset_bidx`).
    if item_preview_route(rest) || matches!(rest, ["statistics"]) {
        return Ok(None);
    }
    let pairs = query_pairs(raw_query);
    let mut specs = parse_assets(&pairs)?;
    // Bands chosen on an asset with band math, which the shared parser has kept: dropped
    // here, so the options are given back even when no other asset chooses any.
    let mut dropped = false;
    if let Some(spec) = specs.iter().find(|s| s.expression.is_some()) {
        if !matches!(rest, ["point", _]) {
            return Err(detail(
                StatusCode::BAD_REQUEST,
                format!("assets={}|expression= is not supported on this item route yet; use `expression`", spec.name),
            ));
        }
        // An asset's band math is over all of its bands, and wins over its `bidx`.
        for spec in specs.iter_mut().filter(|s| s.expression.is_some()) {
            dropped |= spec.indexes.take().is_some();
        }
    }
    if !dropped && specs.iter().all(|s| s.indexes.is_none()) {
        return Ok(None);
    }
    let by_asset = matches!(rest, ["info" | "info.geojson" | "asset_statistics"] | ["point", _]);
    if specs.len() > 1 && !by_asset {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "`|bidx=` on several assets is not supported on this item route yet",
        ));
    }
    let own: Vec<u16> = pairs
        .iter()
        .filter(|(k, _)| k == "bidx")
        .flat_map(|(_, v)| v.split(','))
        .filter_map(|b| b.trim().parse().ok())
        .collect();
    Ok(Some((specs.into_iter().filter_map(|s| s.indexes.map(|i| (s.name, i))).collect(), own)))
}

/// Whether an `assets` option may be band math (`red|expression=b1*2`): a look at the
/// decoded values that spares the requests without it a parse of their assets.
pub(in crate::http) fn asset_math_asked(pairs: &[(String, String)]) -> bool {
    pairs.iter().any(|(k, v)| k == "assets" && v.split('|').skip(1).any(|option| option.starts_with("expression=")))
}

/// An item's preview, which the `/stac` preview stacks as rio-tiler does, each asset's own
/// options with it (`expand_stac_asset_bidx`).
pub(in crate::http) fn item_preview_route(rest: &[&str]) -> bool {
    match rest {
        ["preview", ..] => true,
        [one] => one.starts_with("preview."),
        _ => false,
    }
}

/// The parameters the shared parser checks that FastAPI validates on titiler-pgstac's
/// routes, where a value it cannot read is a 422.
pub(super) const CHECKED: [&str; 11] =
    ["coord_crs", "dst_crs", "crs", "max_size", "width", "height", "nodata", "unscale", "return_mask", "buffer", "padding"];

/// Whether an item's route reads `name`, one of [`CHECKED`], as titiler-pgstac's routes do
/// (each asked with each, 2026-11-26): what a route reads FastAPI validates, a 422 when it
/// cannot be read, before the item is looked for; what it does not read it passes over.
pub(super) fn item_route_reads(method: &Method, rest: &[&str], name: &str) -> bool {
    if matches!(name, "algorithm" | "algorithm_params") {
        return item_applies_algorithm(rest);
    }
    const TILE: [&str; 5] = ["nodata", "unscale", "return_mask", "buffer", "padding"];
    const PICTURE: [&str; 8] = ["coord_crs", "dst_crs", "max_size", "width", "height", "nodata", "unscale", "return_mask"];
    let reads = |list: &[&str]| list.contains(&name);
    // A size in the path is the size: `width` and `height` in the query are not read.
    let sized = |list: &[&str]| reads(list) && !matches!(name, "width" | "height");
    let named = |seg: &str, route: &str| seg == route || seg.strip_prefix(route).is_some_and(|ext| ext.starts_with('.'));
    match rest {
        ["tiles", _, _, _, _] | [_, "tilejson.json" | "map.html"] => reads(&TILE),
        ["point", _] => matches!(name, "coord_crs" | "nodata" | "unscale"),
        ["bbox", _, _] => sized(&PICTURE),
        ["bbox", _] => reads(&PICTURE),
        ["feature", _] => sized(&PICTURE),
        [one] if named(one, "feature") => reads(&PICTURE),
        // A preview is of the whole item, in no system but the one it is drawn in.
        ["preview", _] => sized(&PICTURE[1..]),
        [one] if named(one, "preview") => reads(&PICTURE[1..]),
        ["statistics"] if *method == Method::POST => matches!(name, "coord_crs" | "dst_crs" | "max_size" | "width" | "height" | "nodata" | "unscale"),
        ["statistics" | "asset_statistics"] => matches!(name, "max_size" | "width" | "height" | "nodata" | "unscale"),
        _ => false,
    }
}

/// Whether an item's route applies `algorithm`: as a mosaic's routes, and its preview and
/// statistics; not its point, `asset_statistics` or `info`.
pub(super) fn item_applies_algorithm(rest: &[&str]) -> bool {
    match rest {
        ["preview" | "statistics", ..] => true,
        [one] if one.starts_with("preview.") => true,
        _ => applies_algorithm(rest),
    }
}

/// Whether an item's route passes over the parameter `name`, one the shared parser checks
/// (or `algorithm` and its parameters) but the route does not read: the request goes on
/// without it, as in titiler-pgstac.
pub(in crate::http) fn item_passes_over(method: &Method, rest: &[&str], name: &str) -> bool {
    (CHECKED.contains(&name) || matches!(name, "algorithm" | "algorithm_params")) && !item_route_reads(method, rest, name)
}

/// Whether the shared parser's complaint `e` is about a parameter [`item_passes_over`].
pub(in crate::http) fn item_passes_over_error(method: &Method, rest: &[&str], e: &str) -> bool {
    error_parameter(e).is_some_and(|name| item_passes_over(method, rest, name))
}

/// What the router does with `/collections/{c}/items/{i}/...`.
pub(in crate::http) enum ItemRoute {
    /// Run the `/stac` handlers over this item, then pass the answer through [`item_fixup`].
    Stac(Arc<StacItem>, Option<ItemExtent>),
    /// Already answered.
    Done(Resp),
}

/// Where an item lies and the zooms it is worth tiling at, as rio-tiler's STAC reader
/// derives them: from the projection extension when the item has it, else from its bbox.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::http) struct ItemExtent {
    pub(super) wgs84: [f64; 4],
    /// The same extent in Web Mercator, when every edge can be placed there.
    pub(super) mercator: Option<[f64; 4]>,
    pub(super) minzoom: i64,
    pub(super) maxzoom: i64,
}

/// A raster grid in its own coordinate system: `[west, south, east, north]` and its size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ProjGrid {
    pub(super) bounds: [f64; 4],
    pub(super) width: f64,
    pub(super) height: f64,
}

/// `proj:code`/`proj:epsg` of an item's properties or of one asset, as one comparable string.
pub(super) fn proj_crs_string(obj: &Value) -> Option<String> {
    if let Some(code) = obj.get("proj:code").and_then(Value::as_str) {
        return Some(code.to_string());
    }
    obj.get("proj:epsg").and_then(Value::as_i64).map(|e| format!("EPSG:{e}"))
}

pub(super) fn proj_grid_of(obj: &Value) -> Option<ProjGrid> {
    let t: Vec<f64> = obj
        .get("proj:transform")?
        .as_array()?
        .iter()
        .map(Value::as_f64)
        .collect::<Option<_>>()?;
    let shape: Vec<f64> =
        obj.get("proj:shape")?.as_array()?.iter().map(Value::as_f64).collect::<Option<_>>()?;
    if t.len() < 6 || shape.len() != 2 || t[0] == 0.0 || t[4] == 0.0 {
        return None;
    }
    let (height, width) = (shape[0], shape[1]);
    let (x0, y0) = (t[2], t[5]);
    let (x1, y1) = (x0 + t[0] * width, y0 + t[4] * height);
    Some(ProjGrid { bounds: [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)], width, height })
}

/// The grid rio-tiler gives an item: the union of its assets' grids at the finest asset's
/// resolution, or the item-level projection fields. `None` when the item does not say.
pub(super) fn item_proj_grid(item: &Value, readable: &[String]) -> Option<ProjGrid> {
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
            grids.iter().fold(init, |acc, (g, _, _)| f(acc, g.bounds[i]))
        };
        let bounds = [
            fold(0, f64::min, f64::INFINITY),
            fold(1, f64::min, f64::INFINITY),
            fold(2, f64::max, f64::NEG_INFINITY),
            fold(3, f64::max, f64::NEG_INFINITY),
        ];
        let (_, xres, yres) = grids.iter().copied().min_by(|a, b| {
            (a.1.abs(), a.2.abs()).partial_cmp(&(b.1.abs(), b.2.abs())).unwrap_or(std::cmp::Ordering::Equal)
        })?;
        let height = ((bounds[3] - bounds[1]) / yres).floor().abs();
        let width = ((bounds[2] - bounds[0]) / xres).floor().abs();
        return Some(ProjGrid { bounds, width, height });
    }
    item_crs.as_ref()?;
    proj_grid_of(props)
}

/// Twenty-one points along each edge of a box.
pub(super) fn edge_points(b: [f64; 4]) -> Vec<(f64, f64)> {
    let mut pts = Vec::with_capacity(84);
    for i in 0..=20 {
        let f = i as f64 / 20.0;
        let (x, y) = (b[0] + f * (b[2] - b[0]), b[1] + f * (b[3] - b[1]));
        pts.extend([(x, b[3]), (x, b[1]), (b[0], y), (b[2], y)]);
    }
    pts
}

/// Extent and zoom range of a grid, following rio-tiler: bounds from twenty-one points per
/// edge, zooms from the size the grid would have once warped to Web Mercator.
pub(super) fn grid_extent(crs: &CrsModel, grid: ProjGrid) -> ItemExtent {
    let lonlat: Vec<(f64, f64)> =
        edge_points(grid.bounds).iter().map(|&(x, y)| crs.to_lonlat_deg(x, y)).collect();
    let span = |pts: &[(f64, f64)]| -> Option<[f64; 4]> {
        if pts.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
            return None;
        }
        Some(pts.iter().fold(
            [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            |a, p| [a[0].min(p.0), a[1].min(p.1), a[2].max(p.0), a[3].max(p.1)],
        ))
    };
    let wgs84 = span(&lonlat).unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let merc_pts: Vec<(f64, f64)> = if matches!(crs, CrsModel::Epsg3857) {
        edge_points(grid.bounds)
    } else {
        lonlat.iter().map(|&(lon, lat)| lonlat_deg_to_mercator(lon, lat)).collect()
    };
    let mercator = span(&merc_pts);
    // The same rule `/cog` and `/stac` TileJSON use, on the item's grid.
    let pixel_to_crs = cogzilla_raster::Affine2D {
        a: (grid.bounds[2] - grid.bounds[0]) / grid.width,
        b: 0.0,
        c: grid.bounds[0],
        d: 0.0,
        e: -(grid.bounds[3] - grid.bounds[1]) / grid.height,
        f: grid.bounds[3],
    };
    let (minzoom, maxzoom) =
        crs.web_mercator_zoom_range(&pixel_to_crs, grid.width as u32, grid.height as u32, 1.0);
    ItemExtent { wgs84, mercator, minzoom: i64::from(minzoom), maxzoom: i64::from(maxzoom) }
}

/// The extent of an item. The coordinate system comes from one of its rasters: the first
/// asset asked for, or the first that can be read.
pub(super) async fn item_extent(
    ctx: &Ctx<'_>,
    doc: &Value,
    item: &StacItem,
    readable: &[String],
    pq: &ParsedQuery,
) -> Result<ItemExtent, Resp> {
    let Some(grid) = item_proj_grid(doc, readable) else {
        // No projection metadata: rio-tiler falls back to the item's bbox and every zoom.
        let b = item.bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let (x0, y0) = lonlat_deg_to_mercator(b[0], b[1]);
        let (x1, y1) = lonlat_deg_to_mercator(b[2], b[3]);
        let mercator = [x0, y0, x1, y1].iter().all(|v| v.is_finite()).then_some([x0, y0, x1, y1]);
        return Ok(ItemExtent { wgs84: b, mercator, minzoom: 0, maxzoom: 24 });
    };
    let wanted = pq.assets.first().map(|a| a.split('|').next().unwrap_or(a).to_string());
    let href = match &wanted {
        Some(name) => item.asset_href(name),
        None => readable.iter().find_map(|name| item.asset_href(name)),
    };
    let Some(href) = href else {
        return Err(detail(StatusCode::NOT_FOUND, "the item has no readable raster asset"));
    };
    let crs = async {
        let cog = ctx.engine.store.open_uri(href).await?;
        ctx.engine.get_or_build_crs(&cog)
    }
    .await
    .map_err(|e| engine_error(&e))?;
    Ok(grid_extent(&crs, grid))
}

/// An item tile asked for without an extension: a JPEG when every pixel is valid and a
/// PNG when some are not, as TiTiler chooses.
pub(in crate::http) async fn item_tile_auto_format(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    mut treq: crate::engine::TileRequest,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let formula = pq
        .color_formula
        .as_deref()
        .map(cogzilla_kernel::ColorFormula::parse)
        .transpose()
        .map_err(EngineError::BadRequest)?;
    treq.format = OutputFormat::RawRgba;
    let mut rgba = engine.tiler.render_multi_cog_tile(cogs, &treq).await?.to_vec();
    if let Some(formula) = formula {
        formula.apply_buffer_in_place(&mut rgba, 4);
    }
    let dim = treq.tile_size as usize;
    let opaque = rgba.len() == dim * dim * 4 && rgba.chunks_exact(4).all(|p| p[3] == 255);
    let (format, content_type) =
        parse_ext_format(if opaque { "jpg" } else { "png" }, None, pq.jpeg_quality)?;
    Ok((encode_rgba_output_colour(dim, dim, &rgba, format, pq.return_mask), content_type))
}

/// The place a tile already says it lies, written as titiler-pgstac writes it: degrees
/// are `EPSG/0/4326` (the shared routes say `OGC/0/CRS84`), and a number is a Python float.
pub(super) fn respelled(resp: Resp) -> Resp {
    let read = |name: &str| resp.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let (Some(bbox), Some(crs)) = (read("content-bbox"), read("content-crs")) else {
        return resp;
    };
    let epsg = if crs.contains("OGC/0/CRS84") || crs.contains("EPSG/0/4326") {
        4326
    } else if let Some(rest) = crs.split("EPSG/0/").nth(1) {
        let digits = rest.trim_end_matches(['>', ' ']);
        match digits.parse::<u16>() {
            Ok(code) => code,
            Err(_) => return resp,
        }
    } else {
        return resp;
    };
    let numbers: Vec<f64> = bbox.split(',').filter_map(|n| n.trim().parse().ok()).collect();
    match numbers[..] {
        [west, south, east, north] => placed(resp, [west, south, east, north], epsg),
        _ => resp,
    }
}

/// An item's tile or `bbox` picture with where it lies, as titiler-pgstac's item routes
/// say it: the tile's bounds in Web Mercator, or the box in the system it was drawn in
/// (for any supported CRS). A preview or a posted shape is placed by [`item_drawn_placed`].
pub(in crate::http) fn item_placed(resp: Resp, sub: &[&str], raw_query: &str) -> Resp {
    if resp.status() != StatusCode::OK {
        return resp;
    }
    // A parameter as the handlers that drew the picture read it: by its key, percent-decoded
    // as Starlette decodes it, and the last one given.
    let asked = |key: &str| {
        raw_query
            .split('&')
            .rev()
            .filter_map(|pair| pair.split_once('='))
            .find(|(k, _)| crate::http::query_key(k) == key)
            .map(|(_, v)| crate::http::percent_decode(v))
    };
    match sub {
        ["tiles", "WebMercatorQuad", z, x, y] => {
            let (Ok(z), Ok(x), Some((y, _, _))) = (z.parse::<u8>(), x.parse::<u32>(), crate::http::parse_y_scale_ext(y)) else {
                return resp;
            };
            if z > 30 || u64::from(x.max(y)) >= 1u64 << z {
                return resp;
            }
            // A buffered tile reaches past its bounds by an amount that depends on its
            // size: it goes without the headers sooner than with the wrong ones.
            if asked("buffer").is_some_and(|b| b.parse::<f64>() != Ok(0.0)) {
                return respelled(resp);
            }
            let (west, south, east, north) = tile_bounds_3857(TileCoord { z, x, y });
            placed(resp, [west, south, east, north], 3857)
        }
        ["tiles", ..] => respelled(resp),
        ["bbox", seg] | ["bbox", seg, _] => {
            let Some((bbox, _)) = crate::http::parse_bbox4(seg) else {
                return resp;
            };
            let parse_sys = |key: &str, default: (CrsModel, u16)| match asked(key)
                .as_deref()
                .map(crate::http::parse_coord_crs_with_epsg)
            {
                None => Some(default),
                Some(Ok(pair)) => Some(pair),
                Some(Err(_)) => None,
            };
            let Some((given_crs, given_epsg)) = parse_sys("coord_crs", (CrsModel::Geographic, 4326)) else {
                return resp;
            };
            let Some((drawn_crs, drawn_epsg)) = parse_sys("dst_crs", (given_crs.clone(), given_epsg)) else {
                return resp;
            };
            let bounds = if given_epsg == drawn_epsg {
                bbox
            } else {
                let Ok(wgs_bbox) = crate::http::bbox_to_wgs84(bbox, Some(&given_crs)) else {
                    return resp;
                };
                if drawn_epsg == 4326 {
                    wgs_bbox
                } else {
                    let Ok(reproj) = crate::http::reproject_wgs84_bounds(wgs_bbox, &drawn_crs) else {
                        return resp;
                    };
                    reproj
                }
            };
            if bounds.iter().any(|c| !c.is_finite()) || bounds[0] >= bounds[2] || bounds[1] >= bounds[3] {
                return resp;
            }
            let spelled = asked("dst_crs").or_else(|| asked("coord_crs"));
            placed_as(resp, bounds, drawn_epsg, spelled.as_deref())
        }
        _ => resp,
    }
}

/// An item's preview or posted `feature` picture with where it lies, from what the `/stac`
/// handler that drew it worked out (the raster's own system for a preview): the place
/// [`item_placed`] cannot tell from the path, in titiler-pgstac's spelling.
pub(in crate::http) fn item_drawn_placed(resp: Resp, sub: &[&str], drawn: Option<([f64; 4], Option<u16>, bool)>) -> Resp {
    let picture = match sub {
        ["preview", ..] | ["feature", ..] => true,
        [one] => one.starts_with("preview.") || one.starts_with("feature."),
        _ => false,
    };
    match drawn {
        Some((bounds, Some(epsg), crs84)) if picture && bounds.iter().all(|c| c.is_finite()) => {
            placed_as(resp, bounds, epsg, crs84.then_some("CRS84"))
        }
        _ => resp,
    }
}

/// Band math on an item's statistics, as titiler-pgstac reads it: `b1..bn` over the bands
/// of the assets stacked in order, and never an asset's name (`Invalid band/asset name`).
/// Which bands there are is the stack's to say (`expand_stac_asset_bidx`).
pub(in crate::http) fn check_item_band_math_names(expression: &str) -> Result<(), EngineError> {
    Program::parse(expression, MAX_BANDS_PER_ITEM).map(|_| ()).map_err(EngineError::BadRequest)
}

/// Make a `/stac` answer read the way titiler-pgstac's item routes do.
pub(in crate::http) fn item_fixup(
    sub: &[&str],
    extent: Option<&ItemExtent>,
    raw_query: &str,
    body: Bytes,
    content_type: &'static str,
) -> Result<(Bytes, &'static str), Resp> {
    // TiTiler names the media type after the extension that was asked for.
    if let ["tiles", .., last] = sub
        && last.ends_with(".jpg")
        && content_type == "image/jpeg"
    {
        return Ok((body, "image/jpg"));
    }
    let wants_json = matches!(sub, ["info" | "info.geojson"] | ["point", _] | [_, "tilejson.json"]);
    if !wants_json {
        return Ok((body, content_type));
    }
    let Ok(mut doc) = serde_json::from_slice::<Value>(&body) else {
        return Ok((body, content_type));
    };
    // Per-asset fields the `/stac` routes add and titiler-pgstac does not have.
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
            // The feature is the item's extent, not its footprint.
            if let Some(e) = extent {
                let [w, s, e_, n] = e.wgs84;
                doc["bbox"] = json!([w, s, e_, n]);
                doc["geometry"] = json!({
                    "type": "Polygon",
                    "coordinates": [[[w, s], [e_, s], [e_, n], [w, n], [w, s]]]
                });
            }
        }
        ["point", _] => {
            if let Some(names) = doc.get_mut("band_names").and_then(Value::as_array_mut) {
                for (i, name) in names.iter_mut().enumerate() {
                    *name = json!(format!("b{}", i + 1));
                }
            }
            // The `/stac` handler returns the bands as they are; band math is applied here,
            // each asset's own first.
            let pairs = query_pairs(raw_query);
            if let Err(message) = point_asset_math(&mut doc, &pairs) {
                return Err(detail(StatusCode::BAD_REQUEST, message));
            }
            if let Some(expression) = request_expression(&pairs) {
                let values = doc["values"].as_array().cloned().unwrap_or_default();
                let descriptions: Vec<String> = doc["band_descriptions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|d| d.as_str().map(str::to_string))
                    .collect();
                match point_expression(expression, &values, &descriptions) {
                    Ok((values, names, described)) => {
                        doc["values"] = json!(values);
                        doc["band_names"] = json!(names);
                        doc["band_descriptions"] = json!(described);
                    }
                    Err(message) => return Err(detail(StatusCode::BAD_REQUEST, message)),
                }
            }
        }
        [_, "tilejson.json"] => {
            if let Some(e) = extent {
                let pairs = query_pairs(raw_query);
                doc["bounds"] = json!(e.wgs84);
                if query_value(&pairs, "minzoom").is_none() {
                    doc["minzoom"] = json!(e.minzoom);
                }
                if query_value(&pairs, "maxzoom").is_none() {
                    doc["maxzoom"] = json!(e.maxzoom);
                }
                let minzoom = doc["minzoom"].clone();
                doc["center"] =
                    json!([(e.wgs84[0] + e.wgs84[2]) / 2.0, (e.wgs84[1] + e.wgs84[3]) / 2.0, minzoom]);
            }
        }
        _ => {}
    }
    Ok((Bytes::from(doc.to_string()), content_type))
}

/// The asset media types rio-tiler reads by default. An asset with no type is taken too.
pub(super) const READABLE_ASSET_TYPES: [&str; 12] = [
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

/// The asset names titiler-pgstac offers for an item, in the order it lists them.
pub(super) fn readable_assets(item: &Value) -> Vec<String> {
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
pub(super) fn urlencode_doseq(obj: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    jsonb_key_order(&mut keys);
    let mut out = Vec::new();
    for k in keys {
        match &obj[&k] {
            Value::Array(items) => {
                out.extend(items.iter().map(|i| format!("{}={}", quote_plus(&k), quote_plus(&py_str(i)))));
            }
            other => out.push(format!("{}={}", quote_plus(&k), quote_plus(&py_str(other)))),
        }
    }
    out.join("&")
}

/// One of an item's STAC renders, the way TiTiler presents it.
pub(super) struct ItemRender {
    pub(super) name: String,
    /// The render with `asset_bidx` and `asset_expression` folded into the asset names.
    pub(super) params: serde_json::Map<String, Value>,
    /// Whether it can make a tile request: it has to name assets.
    pub(super) valid: bool,
}

/// The renders in an item's properties, in jsonb key order.
pub(super) fn item_renders(item: &Value) -> Vec<ItemRender> {
    let Some(renders) = item.pointer("/properties/renders").and_then(Value::as_object) else {
        return Vec::new();
    };
    let as_list = |v: &Value| match v {
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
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
            Some(v) if py_truthy(v) => as_list(v).iter().map(py_str).collect(),
            _ => Vec::new(),
        };
        if !assets.is_empty() {
            let mut options: Vec<Vec<String>> = vec![Vec::new(); assets.len()];
            for (key, label) in [("asset_bidx", "bidx"), ("asset_expression", "expression")] {
                let Some(value) = params.remove(key) else {
                    continue;
                };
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
            params.insert("assets".into(), Value::Array(merged));
        }
        out.push(ItemRender { name, params, valid: !assets.is_empty() });
    }
    out
}

/// A render as `GET {base}/renders/{id}` returns it. TiTiler puts the item into every link
/// as `url=`, and for an item read from pgSTAC that is its Python name, `<Item id=...>`.
pub(super) fn item_render_json(host: &str, base: &str, item_id: &str, render: &ItemRender) -> Value {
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

/// Routes of the item family that titiler-pgstac refuses without `assets`.
pub(super) fn item_route_needs_assets(rest: &[&str]) -> bool {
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

/// An item's `preview/{width}x{height}.{format}` with a side of zero, as the
/// `preview.{format}` it stands for: a zero is a side left to follow the other, or
/// `max_size` when both are, as TiTiler has it. The side that is given goes into the query,
/// where it outranks `max_size` as it does in rio-tiler. Any other path is left alone.
pub(in crate::http) fn item_preview_by_query(rest: &[&str], pq: &mut ParsedQuery) -> Option<String> {
    let ["preview", dims] = rest else { return None };
    let (sides, ext) = dims.split_once('.')?;
    let (w, h) = sides.split_once('x')?;
    let (w, h) = (w.parse::<u32>().ok()?, h.parse::<u32>().ok()?);
    if (w != 0 && h != 0) || w > MAX_PART_SIDE || h > MAX_PART_SIDE {
        return None;
    }
    pq.width = (w != 0).then_some(w);
    pq.height = (h != 0).then_some(h);
    Some(format!("preview.{ext}"))
}

/// Resolve the item behind `/collections/{collection}/items/{item_id}/...` and answer what
/// is specific to titiler-pgstac. Everything else goes to the `/stac` handlers.
pub(in crate::http) async fn item_route(
    ctx: &Ctx<'_>,
    method: &Method,
    collection: &str,
    item_id: &str,
    rest: &[&str],
    pq: &ParsedQuery,
    body: Option<Bytes>,
) -> ItemRoute {
    use ItemRoute::Done;
    let Some(pg) = ctx.engine.pgstac() else {
        return Done(detail(
            StatusCode::SERVICE_UNAVAILABLE,
            "pgSTAC is not configured: set DATABASE_URL, or PGHOST and the other PG* variables",
        ));
    };
    // What FastAPI answers before the item is looked for: the method, then the path.
    let pairs = query_pairs(ctx.raw_query);
    if let Some(resp) = item_path_error(method, rest, pq, &pairs) {
        return Done(resp);
    }
    let base = format!("/collections/{collection}/items/{item_id}");
    let (collection, item_id) = (percent_decode(collection), percent_decode(item_id));
    let doc = match pg.get_item_cached(&collection, &item_id).await {
        Ok(Some(doc)) => doc,
        Ok(None) => {
            return Done(detail(
                StatusCode::NOT_FOUND,
                format!("No item '{item_id}' found in '{collection}' collection"),
            ));
        }
        Err(e) => return Done(db_error(&e)),
    };
    let readable = readable_assets(&doc);
    let self_href = doc
        .get("links")
        .and_then(Value::as_array)
        .and_then(|links| links.iter().find(|l| l["rel"] == "self"))
        .and_then(|l| l["href"].as_str())
        .unwrap_or("");
    let mut item = stac_item_from_json(&doc, self_href);
    // `/stac` goes by an href's extension where an asset has no media type. Here every
    // asset `/assets` lists can be read, whatever its href looks like.
    for name in &readable {
        if !item.assets.contains_key(name)
            && let Some(href) = doc["assets"][name]["href"].as_str().filter(|h| !h.is_empty())
        {
            item.assets.insert(
                name.clone(),
                crate::stac::StacAssetMeta::cog(crate::stac::resolve_href(self_href, href)),
            );
        }
    }
    // With no `self` link a relative href is relative to nothing: such an asset is not
    // read from wherever the server happens to run.
    if self_href.is_empty() {
        item.assets.retain(|name, _| {
            doc["assets"][name]["href"].as_str().is_some_and(|h| h.contains("://") || h.starts_with('/'))
        });
    }
    let item = Arc::new(item);
    let get = *method == Method::GET;

    match rest {
        ["assets"] if get => return Done(json_resp(StatusCode::OK, &json!(readable))),
        ["renders"] if get => {
            let renders: serde_json::Map<String, Value> = item_renders(&doc)
                .iter()
                .map(|r| (r.name.clone(), item_render_json(ctx.host, &base, &item_id, r)))
                .collect();
            return Done(json_resp(
                StatusCode::OK,
                &json!({ "renders": renders, "links": [{
                    "href": format!("{}{base}/renders", ctx.host),
                    "rel": "self",
                    "type": "application/json",
                    "title": "List STAC Renders metadata"
                }]}),
            ));
        }
        ["renders", render_id] if get => {
            let wanted = percent_decode(render_id);
            return Done(match item_renders(&doc).iter().find(|r| r.name == wanted) {
                Some(r) => json_resp(StatusCode::OK, &item_render_json(ctx.host, &base, &item_id, r)),
                None => detail(StatusCode::NOT_FOUND, "Render not found"),
            });
        }
        ["WMTSCapabilities.xml"] if get => {
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await {
                Ok(e) => e,
                Err(r) => return Done(r),
            };
            let source = WmtsSource {
                title: "TiTiler",
                bounds: extent.wgs84,
                minzoom: extent.minzoom,
                maxzoom: extent.maxzoom,
                // Each render that can make a tile is a layer.
                default_layers: item_renders(&doc)
                    .into_iter()
                    .filter(|r| r.valid)
                    .map(|r| (r.name, urlencode_doseq(&r.params)))
                    .collect(),
            };
            return Done(wmts(ctx, &base, source, &pairs));
        }
        ["tiles"] | ["tiles", _] if get => {
            if let ["tiles", tms] = rest
                && let Err(r) = check_tms(tms)
            {
                return Done(r);
            }
            if let Some(r) = tileset_format_error(&pairs) {
                return Done(r);
            }
            let extent = match item_extent(ctx, &doc, &item, &readable, pq).await {
                Ok(e) => e,
                Err(r) => return Done(r),
            };
            let metadata = json!({
                "bounds": extent.wgs84, "minzoom": extent.minzoom, "maxzoom": extent.maxzoom
            });
            return Done(match rest {
                ["tiles", tms] => tileset(ctx, &base, &metadata, tms, &pairs),
                _ => tilesets(ctx, &base, &metadata, &pairs),
            });
        }
        _ => {}
    }

    if let (["tiles", _, _, _, _] | [_, "tilejson.json" | "map.html"], Some(resp)) = (rest, tile_bounds_error(&pairs)) {
        return Done(resp);
    }
    if let (["point", _], Some(resp)) = (rest, point_query_error(&pairs)) {
        return Done(resp);
    }
    if item_route_needs_assets(rest) {
        if pq.assets.is_empty() {
            return Done(missing_query_param("assets"));
        }
        for asset in &pq.assets {
            let name = asset.split('|').next().unwrap_or(asset);
            if !readable.iter().any(|r| r == name) {
                let known: Vec<String> = readable.iter().map(|r| format!("'{r}'")).collect();
                return Done(detail(
                    StatusCode::NOT_FOUND,
                    format!("'{name}' is not valid, should be one of [{}]", known.join(", ")),
                ));
            }
        }
    }
    // The routes whose answer depends on where the item lies.
    let needs_extent = matches!(rest, ["info.geojson"] | ["tiles", _, _, _, _] | [_, "tilejson.json"]);
    let extent = if needs_extent {
        match item_extent(ctx, &doc, &item, &readable, pq).await {
            Ok(e) => Some(e),
            Err(r) => return Done(r),
        }
    } else {
        None
    };
    // A tile that does not touch the item is a 404, as in rio-tiler's `tile_exists`.
    if let (["tiles", "WebMercatorQuad", zs, xs, ys], Some(m)) =
        (rest, extent.as_ref().and_then(|e| e.mercator))
        && let Some((y, _, _)) = parse_y_scale_ext(ys)
        && let Ok(Some(tile)) = parse_zxy(zs, xs, y)
    {
        let TileCoord { z, x, y } = tile;
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let touches = min_x < m[2] && max_x > m[0] && max_y > m[1] && min_y < m[3];
        if !touches {
            return Done(detail(
                StatusCode::NOT_FOUND,
                format!("Tile(x={x}, y={y}, z={z}) is outside bounds"),
            ));
        }
    }
    // Band math on one asset, and bands chosen on each of several, are things the search
    // routes draw and the `/stac` ones do not: a tile or a box of this item with either
    // is drawn by the search routes, from this item alone. So are the statistics of a
    // posted feature, which titiler-pgstac works out for an item as for a mosaic of it.
    let posted_statistics = *method == Method::POST && rest == ["statistics"];
    if (get && item_picture_by_asset(rest, &pairs)) || posted_statistics {
        let assets: std::collections::BTreeMap<String, Value> = doc["assets"]
            .as_object()
            .map(|a| a.iter().filter(|(name, _)| readable.contains(name)).map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let bbox = doc["bbox"].as_array().and_then(|b| match b.len() {
            4 => Some([b[0].as_f64()?, b[1].as_f64()?, b[2].as_f64()?, b[3].as_f64()?]),
            6 => Some([b[0].as_f64()?, b[1].as_f64()?, b[3].as_f64()?, b[4].as_f64()?]),
            _ => None,
        });
        // What is drawn is cached under the item and where its assets are read from.
        let identity = source_identity(&(&collection, &item_id, &item.assets));
        let only = Arc::new(vec![MosaicItem {
            id: item_id.clone(),
            collection: Some(collection.clone()),
            bbox,
            assets,
            self_href: (!self_href.is_empty()).then(|| self_href.to_string()),
        }]);
        let rec = SearchRecord {
            hash: format!("item-{identity:016x}"),
            search: Value::Null,
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: Value::Null,
        };
        let ctx = Ctx {
            engine: ctx.engine,
            host: ctx.host,
            forwarded_prefix: ctx.forwarded_prefix,
            path: ctx.path,
            raw_query: ctx.raw_query,
            if_none_match: ctx.if_none_match,
            only: Some(&only),
        };
        // A tile the grid does not have is outside the item like any other.
        if let ["tiles", _, zs, xs, ys] = rest
            && let (Ok(z), Ok(x), Some((y, _, _))) = (zs.parse::<u32>(), xs.parse::<u64>(), crate::http::parse_y_scale_ext(ys))
            && (z > 30 || x >= (1u64 << z) || u64::from(y) >= (1u64 << z))
        {
            return Done(detail(StatusCode::NOT_FOUND, format!("Tile(x={x}, y={y}, z={z}) is outside bounds")));
        }
        // What only a search reads means nothing to an item, and titiler-pgstac passes it
        // over there: the search routes are not shown it.
        let query = without_search_options(ctx.raw_query);
        // Nor what the item's route passes over, which the search routes would check.
        let query: String = query
            .split('&')
            .filter(|part| {
                let name = crate::http::query_key(part.split('=').next().unwrap_or(part));
                let name = name.as_ref();
                !CHECKED.contains(&name) || item_route_reads(method, rest, name)
            })
            .collect::<Vec<_>>()
            .join("&");
        let (own, pairs) = (crate::http::query::parse_searches_request(&query).common, query_pairs(&query));
        return Done(Box::pin(mosaic_route(&ctx, pg, &base, &rec, rest, body.as_ref(), own, &pairs)).await);
    }
    ItemRoute::Stac(item, extent)
}

/// A query string without the parameters only a search's routes read: how its items are
/// chosen among and how many are looked for.
pub(super) fn without_search_options(raw_query: &str) -> String {
    let algorithm = raw_query.split('&').any(|part| part.split_once('=').is_some_and(|(k, _)| crate::http::query_key(k) == "algorithm"));
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|part| {
            let name = crate::http::query_key(part.split('=').next().unwrap_or(part));
            let name = name.as_ref();
            !matches!(name, "pixel_selection" | "items_limit" | "scan_limit" | "time_limit" | "exitwhenfull" | "skipcovered")
                && (algorithm || name != "algorithm_params")
        })
        .collect();
    kept.join("&")
}

/// Whether an item request is one the search routes draw: a tile or a box whose assets
/// carry band math, or bands of their own on more than one of them, or one asked for as an
/// array. A box is one with a format in its path, as titiler-pgstac's item routes have it.
pub(super) fn item_picture_by_asset(rest: &[&str], pairs: &[(String, String)]) -> bool {
    let picture = match rest {
        ["tiles", "WebMercatorQuad", _, _, _] => true,
        ["bbox", seg] => matches!(crate::http::parse_bbox4(seg), Some((_, Some(_)))),
        // A side of zero follows the other, or the data's own resolution: a size the
        // search routes work out and the `/stac` ones refuse.
        ["bbox", _, dims] if matches!(path_size(dims, pairs), Ok((PartSize::Query { .. }, Some(_)))) => return true,
        ["bbox", _, dims] => matches!(crate::http::parse_wxh_ext(dims), Ok((_, _, Some(_)))),
        _ => false,
    };
    if !picture {
        return false;
    }
    // An array, as `.npy` or as a GeoTIFF, is written by the search routes in the data's
    // own type, as titiler-pgstac writes it; the `/stac` routes write float32.
    let format = rest
        .last()
        .and_then(|last| last.rsplit_once('.'))
        .map(|(_, ext)| ext)
        .filter(|ext| !ext.contains(','))
        .or_else(|| query_value(pairs, "format").or_else(|| query_value(pairs, "f")));
    if matches!(format, Some("npy" | "tif" | "tiff")) {
        return true;
    }
    let Ok(specs) = parse_assets(pairs) else { return false };
    specs.iter().any(|s| s.expression.is_some()) || (specs.len() > 1 && specs.iter().any(|s| s.indexes.is_some()))
}

