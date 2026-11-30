use super::*;


/// Decoded `key=value` pairs in request order.
pub(in crate::http) fn query_pairs(raw_query: &str) -> Vec<(String, String)> {
    raw_query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (percent_decode(k), percent_decode(v))
        })
        .collect()
}

/// The query with its numbers written plainly.
pub(in crate::http) fn plain_numbers(raw_query: &str) -> String {
    cogzilla_pgstac::query_params::plain_numbers(
        raw_query,
        |k| crate::http::query_key(k).into_owned(),
        percent_decode,
    )
}

/// A tile's `tilesize`, `padding` and `buffer` are more than zero, as titiler-pgstac has them.
pub(super) fn tile_bounds_error(pairs: &[(String, String)]) -> Option<Resp> {
    cogzilla_pgstac::query_params::tile_bounds_error(pairs).map(param_error)
}

/// What a point reads of a picture's parameters, checked as a picture's are.
pub(super) fn point_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    let read: Vec<(String, String)> = pairs
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "resampling" | "nodata" | "unscale"))
        .cloned()
        .collect();
    render_query_error(&read)
}

/// What FastAPI refuses of a picture's parameters before anything is drawn. The routes
/// that only describe a mosaic (`tilejson.json`, `map.html`, the WMTS document) take the
/// same parameters as its tiles, and titiler-pgstac checks them there too.
pub(super) fn render_query_error(pairs: &[(String, String)]) -> Option<Resp> {
    let bad = |name: &str, msg: &str| Some(invalid_param("query", name, msg));
    if let Some(resp) = tile_bounds_error(pairs) {
        return Some(resp);
    }
    if let Some(map) = query_value(pairs, "colormap")
        && !map.is_empty()
        && !matches!(map.trim(), "NaN" | "Infinity" | "-Infinity")
        && serde_json::from_str::<Value>(map).map_or(true, |v| v.is_string())
    {
        return Some(detail(StatusCode::BAD_REQUEST, "Could not parse the colormap value."));
    }
    if let Some(resp) = colormap_name_error(pairs) {
        return Some(resp);
    }
    for (key, value) in pairs {
        let number = || py_number(value).is_some();
        let whole = || py_whole(value);
        let wrong = match key.as_str() {
            "rescale" => {
                // Either `min,max` or the same as JSON: `[min,max]`, or a list of those.
                let pair = |v: &Value| v.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(Value::is_number));
                let good = if value.trim_start().starts_with('[') {
                    serde_json::from_str::<Value>(value)
                        .is_ok_and(|v| pair(&v) || v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(pair)))
                } else {
                    let parts: Vec<&str> = value.split(',').collect();
                    parts.len() == 2 && parts.iter().all(|p| py_number(p).is_some())
                };
                (!good).then_some("Input should be a range, as min,max")
            }
            "resampling" | "reproject" => resample_method(key, value).is_none().then_some("Input should be a resampling method"),
            "pixel_selection" => Selection::parse(value).is_none().then_some("Input should be a pixel selection method"),
            // Only the operation is looked at here; what follows it is the tile's to refuse.
            "color_formula" => (value.is_empty()
                || value.starts_with(char::is_whitespace)
                || (cogzilla_kernel::ColorFormula::parse(value).is_err()
                    && !value.split_whitespace().next().is_some_and(|op| {
                        matches!(op.to_ascii_lowercase().as_str(), "gamma" | "sigmoidal" | "saturation")
                    })))
            .then_some("Input should be a colour formula"),
            "nodata" => (!number()).then_some("Input should be a valid number"),
            "unscale" | "return_mask" | "asset_as_band" | "exitwhenfull" | "skipcovered" => {
                parse_bool(value).is_none().then_some("Input should be a valid boolean")
            }
            "items_limit" | "time_limit" | "scan_limit" => (!whole()).then_some("Input should be a valid integer"),
            "algorithm" => crate::http::get_algorithm_json(value).is_err().then_some("Input should be the name of an algorithm"),
            "algorithm_params" => serde_json::from_str::<Value>(value).is_err().then_some("Input should be valid JSON"),
            _ => None,
        };
        if let Some(msg) = wrong {
            return bad(key, msg);
        }
    }
    None
}

/// `scan_limit`, `items_limit`, `time_limit`, `exitwhenfull` and `skipcovered`.
pub(super) fn parse_limits(pairs: &[(String, String)]) -> Result<SearchLimits, Resp> {
    cogzilla_pgstac::query_params::parse_limits(pairs).map_err(param_error)
}

/// `item_lookup`, a `cogzilla` parameter: which lookup lists the items of this request.
pub(super) fn parse_lookup(pairs: &[(String, String)]) -> Result<Lookup, Resp> {
    cogzilla_pgstac::query_params::parse_lookup(pairs).map_err(param_error)
}

/// Where a map tile samples its outline.
pub(super) fn tile_grid(scale: Option<u32>, pq: &ParsedQuery) -> Option<SampleGrid> {
    let side = scale.map_or(pq.tile_size, |s| s.saturating_mul(256));
    SampleGrid::for_image(side, side, true)
}

/// Where a `bbox` or `feature` image samples its box.
pub(super) fn part_grid(size: PartSize, bbox: [f64; 4]) -> Option<SampleGrid> {
    match size {
        PartSize::Exact(w, h) => cogzilla_pgstac::query_params::sample_grid_for_part(Some((w, h)), None, None, None, bbox),
        PartSize::Query { max_size, width, height } => {
            cogzilla_pgstac::query_params::sample_grid_for_part(None, width, height, max_size, bbox)
        }
    }
}

/// Only WGS84 coordinates are taken on the bbox and point routes for now.
pub(super) fn check_coord_crs(pq: &ParsedQuery, pairs: &[(String, String)]) -> Result<(), Resp> {
    // As the shared parser read it, in any spelling of degrees it takes.
    match pq.coord_crs_epsg {
        None | Some(4326) => Ok(()),
        Some(_) => Err(detail(
            StatusCode::BAD_REQUEST,
            format!(
                "coord_crs '{}' is not supported on pgSTAC mosaic routes (use epsg:4326)",
                query_value(pairs, "coord_crs").unwrap_or_default().to_ascii_lowercase()
            ),
        )),
    }
}

/// A position given in the request's `coord_crs`, in degrees.
pub(super) fn in_degrees(pq: &ParsedQuery, pairs: &[(String, String)], x: f64, y: f64) -> Result<(f64, f64), Resp> {
    let (lon, lat) = if pq.coord_crs_3857 {
        mercator_to_lonlat_deg(x, y)
    } else if let Some(ref crs) = pq.coord_crs {
        crs.to_lonlat_deg(x, y)
    } else if let Some(raw) = query_value(pairs, "coord_crs") {
        let (crs, epsg) = crate::http::parse_coord_crs_with_epsg(raw).map_err(|_| {
            detail(
                StatusCode::BAD_REQUEST,
                format!("coord_crs '{}' is not supported on pgSTAC mosaic routes", raw.to_ascii_lowercase()),
            )
        })?;
        if epsg == 4326 { (x, y) } else { crs.to_lonlat_deg(x, y) }
    } else {
        (x, y)
    };
    if !lon.is_finite() || !lat.is_finite() {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "coordinates are outside the domain of coord_crs",
        ));
    }
    Ok((lon, lat))
}

/// All thirteen built-in OGC TileMatrixSets are supported on pgSTAC mosaic routes.
/// An unknown name returns TiTiler's `422` validation error.
pub(super) fn check_tms(tms: &str) -> Result<(), Resp> {
    if cogzilla_tms::lookup_tms(tms).is_some() {
        Ok(())
    } else {
        Err(invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet"))
    }
}
/// `assets=red`, `assets=visual|bidx=3,2,1`, `assets=red|expression=b1*2`.
pub(super) fn parse_assets(pairs: &[(String, String)]) -> Result<Vec<AssetSpec>, Resp> {
    cogzilla_pgstac::query_params::parse_assets_raw(pairs)
        .map(|items| {
            items
                .into_iter()
                .map(|(name, indexes, expression)| AssetSpec { name, indexes, expression })
                .collect()
        })
        .map_err(param_error)
}

pub(super) struct MosaicQuery {
    /// The assets asked for, with their options.
    pub(super) assets: Vec<AssetSpec>,
    /// `asset_as_band`: bands are named after their assets.
    pub(super) asset_as_band: bool,
    pub(super) limits: SearchLimits,
    /// Method for a source already in the tile's projection (`resampling`).
    pub(super) resampling: ResampleMode,
    /// Method for a source that has to be reprojected (`reproject`).
    pub(super) reproject: ResampleMode,
    /// Which lookup lists the items (`item_lookup`).
    pub(super) lookup: Lookup,
    /// `pixel_selection`, when it is not `first`.
    pub(super) selection: Option<Selection>,
    /// Optional `?quality_expr=` score formula for `quality_high`/`quality_low`.
    pub(super) quality_expr: Option<String>,
}

/// TiTiler's two resampling parameters. Both default to nearest neighbour.
pub(super) fn parse_resample(pairs: &[(String, String)], name: &str) -> Result<ResampleMode, Resp> {
    match query_value(pairs, name) {
        None => Ok(ResampleMode::Nearest),
        Some(method) => resample_method(name, method).ok_or_else(|| invalid_param("query", name, "Input should be a resampling method")),
    }
}

/// The method a `resampling` or `reproject` names, of those rasterio has for each: delegates
/// to [`crate::http::query::parse_resample_mode_strict`].
pub(super) fn resample_method(parameter: &str, method: &str) -> Option<ResampleMode> {
    crate::http::query::parse_resample_mode_strict(parameter, method)
}

/// A tileset list or tileset asked for in a format other than `html` and `json`, as FastAPI
/// refuses it.
pub(super) fn tileset_format_error(pairs: &[(String, String)]) -> Option<Resp> {
    let f = query_value(pairs, "f").filter(|f| !matches!(*f, "html" | "json"))?;
    Some(json_resp(
        StatusCode::UNPROCESSABLE_ENTITY,
        &json!({ "detail": [{
            "type": "literal_error",
            "loc": ["query", "f"],
            "msg": "Input should be 'html' or 'json'",
            "input": f,
            "ctx": { "expected": "'html' or 'json'" },
        }] }),
    ))
}

/// A `colormap_name` nobody has, or one not in lower case, as FastAPI refuses it.
pub(super) fn colormap_name_error(pairs: &[(String, String)]) -> Option<Resp> {
    let name = query_value(pairs, "colormap_name")?;
    (ColormapName::from_str_opt(name).is_none() || name.chars().any(char::is_uppercase)).then(|| {
        json_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            &json!({ "detail": [{
                "type": "literal_error",
                "loc": ["query", "colormap_name"],
                "msg": "Input should be the name of a colour map (see /colorMaps)",
                "input": name,
            }] }),
        )
    })
}

pub(super) fn check_mosaic_query(pq: &ParsedQuery, pairs: &[(String, String)]) -> Result<MosaicQuery, Resp> {
    if pq.assets.is_empty() {
        return Err(missing_query_param("assets"));
    }
    // `colormap` is a map written out, never a name; a name nobody has is FastAPI's to refuse.
    if let Some(map) = query_value(pairs, "colormap")
        && !map.is_empty()
        && !map.trim_start().starts_with(['{', '['])
    {
        return Err(detail(StatusCode::BAD_REQUEST, "Could not parse the colormap value."));
    }
    if let Some(resp) = colormap_name_error(pairs) {
        return Err(resp);
    }
    if let Some(e) = pq.errors.iter().find(|e| !own_error(e)) {
        return Err(parse_error(e));
    }
    if pq.has_percentile_rescale() {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "rescale=auto / percentile rescale is not supported on multi-scene pgSTAC mosaic routes; supply numeric min,max",
        ));
    }
    // The shared parser reads any word as a flag; FastAPI reads only the ones that are.
    for flag in ["unscale", "return_mask"] {
        if query_value(pairs, flag).is_some_and(|v| parse_bool(v).is_none()) {
            return Err(invalid_param("query", flag, "Input should be a valid boolean"));
        }
    }
    let assets = parse_assets(pairs)?;
    if assets.is_empty() {
        return Err(missing_query_param("assets"));
    }
    let asset_as_band = match query_value(pairs, "asset_as_band") {
        None => false,
        Some(v) => parse_bool(v)
            .ok_or_else(|| invalid_param("query", "asset_as_band", "Input should be a valid boolean"))?,
    };
    if assets.len() > MAX_ASSETS_PER_ITEM {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            format!("at most {MAX_ASSETS_PER_ITEM} assets per item are supported, got {}", assets.len()),
        ));
    }
    let selection = match query_value(pairs, "pixel_selection") {
        None => None,
        Some(name) => match Selection::parse(name) {
            Some(Selection::First) => None,
            Some(method) => Some(method),
            None => {
                return Err(invalid_param(
                    "query",
                    "pixel_selection",
                    "Input should be 'first', 'highest', 'lowest', 'mean', 'median', 'stdev', 'lastbandlow', 'lastbandhigh', 'count', 'iqr', 'medoid', 'quality_high', 'quality_low', 'p1'..'p99', or 'percentile_1'..'percentile_99'",
                ));
            }
        },
    };
    let quality_expr = pq.quality_expr.clone();
    if quality_expr.is_some() {
        if selection.is_none_or(|s| !s.accepts_quality_expr()) {
            let name = selection.map_or_else(|| "first".into(), Selection::name);
            return Err(detail(
                StatusCode::BAD_REQUEST,
                format!("quality_expr requires pixel_selection=quality_high or quality_low (got {name})"),
            ));
        }
    } else if let Some(method) = selection
        && method.requires_quality_expr()
    {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            format!("pixel_selection={} requires ?quality_expr=...", method.name()),
        ));
    }
    // A tile's `buffer` is taken before this is asked; anything else has none.
    if pq.buffer > 0.0 {
        return Err(detail(StatusCode::BAD_REQUEST, "parameter 'buffer' is for tiles"));
    }
    if pq.unscale && assets.len() > 1 {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "parameter 'unscale' is not supported with more than one asset yet",
        ));
    }
    Ok(MosaicQuery {
        selection,
        quality_expr,
        lookup: parse_lookup(pairs)?,
        assets,
        asset_as_band,
        limits: parse_limits(pairs)?,
        resampling: parse_resample(pairs, "resampling")?,
        reproject: parse_resample(pairs, "reproject")?,
    })
}

/// The answer to a complaint of the shared parser. A value it could not read, of a
/// parameter FastAPI checks in titiler-pgstac, is a 422 as there; anything else (what is
/// not supported here, above all) stays the 400 it was.
pub(super) fn parse_error(e: &str) -> Resp {
    match error_parameter(e) {
        Some(name) if e.starts_with("invalid ") && CHECKED.contains(&name) => {
            let msg = if name.ends_with("crs") { "Value error, invalid CRS format" } else { "Input should be a valid value" };
            invalid_param("query", name, msg)
        }
        _ => detail(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

/// The asset names of a request, once its `expression` is known not to use them: band math
/// is over `b1..bn`, never over asset names.
pub(super) fn expression_names(pq: &ParsedQuery, query: &MosaicQuery) -> Result<Vec<String>, Resp> {
    let names: Vec<String> = query.assets.iter().map(|a| a.name.clone()).collect();
    if let Some(expression) = &pq.expr_raw {
        let words = expression.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        if let Some(name) = words.filter(|w| !w.is_empty()).find(|w| names.iter().any(|n| n == w)) {
            return Err(detail(StatusCode::BAD_REQUEST, format!("Invalid band/asset name '{name}'")));
        }
    }
    Ok(names)
}

/// Whether a tile has to be made from planes, each asset read on its own, rather than by
/// the renderer's single pass over the bands of one raster or the first band of up to
/// three on one grid. Assets on different grids are found out later, from the rasters.
pub(super) fn wants_planes(pq: &ParsedQuery, query: &MosaicQuery) -> bool {
    let math = pq.expr_raw.as_deref();
    let plain = |a: &AssetSpec| a.expression.is_none() && a.indexes.as_ref().is_none_or(|i| i == &[1]);
    query.selection.is_some_and(Selection::by_last_band)
        || math.is_some_and(|e| e.contains(';'))
        || match query.assets.as_slice() {
            [one] => match (&one.expression, &one.indexes) {
                (Some(own), _) => math.is_some() || own.contains(';'),
                (None, Some(indexes)) => math.is_some() || !matches!(indexes.len(), 1 | 3),
                (None, None) => false,
            },
            // Two bands are a picture of their own in TiTiler, not the first of them in grey.
            several => {
                several.len() > MAX_ASSETS_PER_SCENE
                    || !several.iter().all(plain)
                    || (several.len() == 2 && math.is_none())
            }
        }
}
/// Whether band math over planes reads every expression of a request. The renderer's own
/// engine knows names and functions it does not (`ndvi`, `^`, `max(a, b)`); and planes read
/// plain arithmetic only, whose arrays' type the shared typing of band math knows.
pub(super) fn planes_read_all(pq: &ParsedQuery, query: &MosaicQuery) -> bool {
    let reads = |e: &String| Program::parse(e, usize::from(u16::MAX)).is_ok_and(|p| p.plain());
    pq.expr_raw.as_ref().is_none_or(reads) && query.assets.iter().all(|a| a.expression.as_ref().is_none_or(reads))
}

/// Bring the assets and their options to what the tile and image renderer takes, and
/// give back the asset names. The renderer reads either the bands of one raster or the
/// first band of several, so it can honour `bidx` and band math on a single asset, and
/// `bidx=1` on each of several. Anything else is refused rather than drawn differently,
/// and does not come here: it is made from planes ([`wants_planes`]).
pub(super) fn renderer_assets(pq: &mut ParsedQuery, query: &MosaicQuery) -> Result<Vec<String>, Resp> {
    let unsupported = |what: &str| {
        detail(StatusCode::BAD_REQUEST, format!("{what} is not supported by the renderer"))
    };
    // TiTiler 2 takes band indexes per asset only; a bare `bidx` is passed over.
    pq.bidx.clear();
    let names = expression_names(pq, query)?;
    pq.assets = names.clone();
    if names.len() > MAX_ASSETS_PER_SCENE {
        return Err(unsupported(&format!("more than {MAX_ASSETS_PER_SCENE} assets per item")));
    }
    if query.selection.is_some_and(Selection::by_last_band) {
        return Err(unsupported("pixel_selection by the last band"));
    }
    match query.assets.as_slice() {
        [one] => {
            if let Some(expression) = &one.expression {
                if pq.expr_raw.is_some() {
                    return Err(unsupported("an `expression` on top of an asset's own expression"));
                }
                if expression.contains(';') {
                    return Err(unsupported("an asset expression with several results"));
                }
                pq.expr_raw = Some(expression.clone());
            } else if let Some(indexes) = &one.indexes {
                if pq.expr_raw.is_some() {
                    return Err(unsupported("an `expression` over bands chosen with `bidx`"));
                }
                if !matches!(indexes.len(), 1 | 3) {
                    return Err(unsupported("`bidx` with a number of bands other than one or three"));
                }
                pq.bidx = indexes.clone();
            }
        }
        several => {
            let plain = |a: &AssetSpec| a.expression.is_none() && a.indexes.as_ref().is_none_or(|i| i == &[1]);
            if !several.iter().all(plain) {
                return Err(unsupported("options other than `bidx=1` when several assets are given"));
            }
        }
    }
    Ok(names)
}


/// `Ok(None)` is a tile past the edge of the grid. That is not an error in
/// titiler-pgstac: no item covers it, so the answer is empty.
pub(super) fn parse_zxy(zs: &str, xs: &str, y: u32) -> Result<Option<TileCoord>, Resp> {
    let bad = |name: &str| invalid_param("path", name, "Input should be a valid integer");
    let z = zs.parse::<u32>().map_err(|_| bad("z"))?;
    let x = xs.parse::<u32>().map_err(|_| bad("x"))?;
    if z > 30 || (x as u64) >= (1u64 << z) || (y as u64) >= (1u64 << z) {
        return Ok(None);
    }
    Ok(Some(TileCoord { z: z as u8, x, y }))
}

#[derive(Clone, Copy)]
pub(super) struct TmsTileAddr {
    pub(super) matrix: &'static cogzilla_tms::TileMatrixDef,
    pub(super) x: u32,
    pub(super) y: u32,
}

pub(super) fn parse_tms_addr(
    tms_def: &'static cogzilla_tms::TmsDef,
    zs: &str,
    xs: &str,
    y: u32,
) -> Result<Option<TmsTileAddr>, Resp> {
    let bad = |name: &str| invalid_param("path", name, "Input should be a valid integer");
    let _z = zs.parse::<i32>().map_err(|_| bad("z"))?;
    let x = xs.parse::<u32>().map_err(|_| bad("x"))?;
    let Some(m) = tms_def.matrix_by_id(zs) else {
        return Ok(None);
    };
    if (x as u64) >= m.matrix_width || (y as u64) >= m.matrix_height {
        return Ok(None);
    }
    Ok(Some(TmsTileAddr { matrix: m, x, y }))
}

/// The `{lon},{lat}` of a path.
pub(super) fn point_coords(seg: &str) -> Result<(f64, f64), Resp> {
    parse_point_coords(&crate::http::percent_decode(seg)).map_err(param_error)
}

/// The `{width}x{height}[.{format}]` of a path.
pub(super) fn path_size<'a>(dims: &'a str, pairs: &[(String, String)]) -> Result<(PartSize, Option<&'a str>), Resp> {
    let ((max_size, width, height, exact), ext) =
        cogzilla_pgstac::query_params::parse_path_size(dims, pairs).map_err(param_error)?;
    let size = if exact {
        PartSize::Exact(width.unwrap_or(0), height.unwrap_or(0))
    } else {
        PartSize::Query { max_size, width, height }
    };
    Ok((size, ext))
}

/// The answer to a format these routes have no name for: a 422, as FastAPI gives for a
/// path that does not fit.
pub(super) fn format_error(ext: Option<&str>) -> Option<Resp> {
    ext.filter(|e| !e.is_empty() && !is_known_format(e))
        .map(|_| invalid_param("path", "format", "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'"))
}

pub(super) fn part_size_from_query(pairs: &[(String, String)]) -> Result<PartSize, Resp> {
    let (max_size, width, height) =
        cogzilla_pgstac::query_params::parse_part_size_from_query(pairs).map_err(param_error)?;
    Ok(PartSize::Query { max_size, width, height })
}

/// Whether `dst_crs` asks for a grid in Web Mercator metres and not degrees, in any of the
/// spellings the shared parser takes; `unset` when it is not given.
pub(super) fn drawn_in_mercator(pairs: &[(String, String)], unset: bool) -> Result<bool, Resp> {
    match query_value(pairs, "dst_crs").map(|dst| (dst, crate::http::parse_coord_crs_with_epsg(dst))) {
        None => Ok(unset),
        Some((_, Ok((_, 4326)))) => Ok(false),
        Some((_, Ok((_, 3857)))) => Ok(true),
        Some((dst, _)) => Err(detail(
            StatusCode::BAD_REQUEST,
            format!("dst_crs '{dst}' is not supported on pgSTAC mosaic routes (use epsg:4326 or epsg:3857)"),
        )),
    }
}
#[allow(clippy::too_many_arguments)]
/// `normalizedIndex` over several assets is rio-tiler's `(b2 - b1) / (b2 + b1)` of the first
/// two bands: band math, which planes read as TiTiler's pixels, where the renderer reads one
/// raster's bands only. A picture is drawn from -1 to 1 unless `rescale` says otherwise, as the
/// renderer draws the algorithm. (TiTiler, without `rescale`, paints every pixel 127.) An array
/// is the algorithm's values as they are, which TiTiler writes as float32: `true` says so, for
/// band math that would otherwise be doubles. Bare arrays are left to the algorithm.
pub(super) fn normalized_index_as_band_math(pq: &mut ParsedQuery, ext: Option<&str>) -> bool {
    let asked = ext.or(pq.format_param.as_deref());
    if pq.algorithm.as_deref() != Some("normalizedindex")
        || pq.expr_raw.is_some()
        || !pq.asset_exprs.is_empty()
        || pq.assets.len() < 2
        || matches!(asked, Some("bin" | "raw" | "f32"))
    {
        return false;
    }
    pq.algorithm = None;
    pq.expr_raw = Some("(b2-b1)/(b2+b1)".into());
    if pq.rescale.is_empty() && !matches!(asked, Some("npy" | "tif" | "tiff")) {
        pq.rescale.push(RescaleSpec::Numeric(-1.0, 1.0));
    }
    true
}

