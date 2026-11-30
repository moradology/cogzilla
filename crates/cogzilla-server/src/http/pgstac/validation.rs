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

/// The query with its numbers written plainly. titiler-pgstac reads a number as Python
/// does, with space around it, `_` between digits and a whole one as `256.0`; the shared
/// parser reads only the plain spelling, so that is what it is given. A value that is not
/// a number is left for the route to refuse.
pub(in crate::http) fn plain_numbers(raw_query: &str) -> String {
    let plain = |part: &str| -> Option<String> {
        let (key, value) = part.split_once('=')?;
        let key = crate::http::query_key(key);
        let key = key.as_ref();
        let value = percent_decode(value);
        let written = match key {
            "tilesize" | "padding" | "items_limit" | "scan_limit" | "time_limit" | "width" | "height" | "max_size"
                if py_whole(&value) =>
            {
                let n = py_number(&value)?;
                // More padding than the widest kernel reads changes no pixel.
                let n = if key == "padding" { n.min(64.0) } else { n };
                (n.abs() < 1e15).then(|| format!("{}", n as i64))?
            }
            "buffer" => py_number(&value).filter(|n| n.is_finite()).map(|n| format!("{n}"))?,
            _ => return None,
        };
        (written != value).then(|| format!("{key}={written}"))
    };
    // A size of zero is a size not given, as rio-tiler reads it: the pair is dropped.
    let unset = |part: &str| {
        part.split_once('=').is_some_and(|(key, value)| {
            matches!(crate::http::query_key(key).as_ref(), "width" | "height" | "max_size") && py_whole(&percent_decode(value)) && py_number(&percent_decode(value)) == Some(0.0)
        })
    };
    let parts: Vec<String> =
        raw_query.split('&').filter(|part| !unset(part)).map(|part| plain(part).unwrap_or_else(|| part.to_string())).collect();
    parts.join("&")
}

pub(super) fn query_value<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// Python's `urllib.parse.quote_plus`, which is how TiTiler writes query strings back out.
pub(super) fn quote_plus(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}


/// A number as Python reads one from text: space around it and `_` between digits allowed.
pub(super) fn py_number(s: &str) -> Option<f64> {
    let t = s.trim();
    let b = t.as_bytes();
    let between = |i: usize| i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit);
    if !(0..b.len()).all(|i| b[i] != b'_' || between(i)) {
        return None;
    }
    t.replace('_', "").parse::<f64>().ok()
}

/// A whole number as pydantic reads one from text: [`py_number`]'s spelling, digits only
/// but for a fraction of zeros.
pub(super) fn py_whole(s: &str) -> bool {
    let t = s.trim();
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
    !whole.is_empty()
        && whole.bytes().all(|c| c.is_ascii_digit() || c == b'_')
        && !fraction.is_empty()
        && fraction.bytes().all(|c| c == b'0')
        && py_number(whole).is_some()
}

/// Whether the tile engine gathers too little of a raster for this method at this zoom. A
/// method that gathers a pixel's footprint is right there only while the raster has an
/// overview about as coarse as the tile (`sum` comes out at half past that); such a tile
/// is read as a box over its bounds is, which gathers the whole footprint.
pub(super) fn engine_gathers_too_little(crs: &CrsModel, cog: &cogzilla_io::OpenedCog, resample: ResampleMode, zoom: u8) -> bool {
    if !matches!(
        resample,
        ResampleMode::Average | ResampleMode::Mode | ResampleMode::Gauss | ResampleMode::Rms | ResampleMode::Min
            | ResampleMode::Max | ResampleMode::Med | ResampleMode::Q1 | ResampleMode::Q3 | ResampleMode::Sum
    ) {
        return false;
    }
    let full = cog.index.full_res();
    let coarsest = cog.index.ifds.iter().map(|ifd| ifd.width).min().unwrap_or(full.width).max(1);
    let covered = warped_resolution(crs, cog, true).map(|res| res * f64::from(full.width) / f64::from(coarsest));
    let of_tile = 40_075_016.685_578_49 / (256.0 * f64::from(1u32 << u32::from(zoom).min(30)));
    covered.is_none_or(|covered| of_tile > 2.0 * covered)
}

/// A tile's `tilesize`, `padding` and `buffer` are more than zero, as titiler-pgstac has them.
pub(super) fn tile_bounds_error(pairs: &[(String, String)]) -> Option<Resp> {
    // Of a parameter given twice, the last is the one read.
    for key in ["tilesize", "padding", "buffer"] {
        let Some((_, value)) = pairs.iter().rev().find(|(k, _)| k == key) else {
            continue;
        };
        let positive = py_number(value).is_some_and(|n| n > 0.0);
        let wrong = match key {
            "tilesize" | "padding" => (!(py_whole(value) && positive)).then_some("Input should be a whole number greater than 0"),
            "buffer" => (!positive).then_some("Input should be a number greater than 0"),
            _ => None,
        };
        if let Some(msg) = wrong {
            return Some(invalid_param("query", key, msg));
        }
    }
    None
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
    let mut limits = SearchLimits::default();
    let int = |name: &str, max_allowed: i32, slot: &mut i32| -> Result<(), Resp> {
        if let Some(v) = query_value(pairs, name) {
            let given = v
                .parse::<i32>()
                .ok()
                .filter(|n| *n >= 0)
                .ok_or_else(|| invalid_param("query", name, "Input should be a valid integer"))?;
            if given > max_allowed {
                return Err(invalid_param(
                    "query",
                    name,
                    format!("Input should be less than or equal to {max_allowed}"),
                ));
            }
            // Zero is no limit given, as in titiler-pgstac: the default stands.
            if given > 0 {
                *slot = given;
            }
        }
        Ok(())
    };
    int("scan_limit", 100_000, &mut limits.scan_limit)?;
    int("items_limit", 10_000, &mut limits.items_limit)?;
    int("time_limit", 60, &mut limits.time_limit_secs)?;
    let boolean = |name: &str, slot: &mut bool| -> Result<(), Resp> {
        if let Some(v) = query_value(pairs, name) {
            *slot = parse_bool(v)
                .ok_or_else(|| invalid_param("query", name, "Input should be a valid boolean"))?;
        }
        Ok(())
    };
    boolean("exitwhenfull", &mut limits.exitwhenfull)?;
    boolean("skipcovered", &mut limits.skipcovered)?;
    Ok(limits)
}

/// `item_lookup`, a `cogzilla` parameter: which lookup lists the items of this request.
pub(super) fn parse_lookup(pairs: &[(String, String)]) -> Result<Lookup, Resp> {
    match query_value(pairs, "item_lookup") {
        None => Ok(Lookup::Configured),
        Some("lean") => Ok(Lookup::Lean),
        Some("geojsonsearch") => Ok(Lookup::Reference),
        Some(other) => Err(detail(
            StatusCode::BAD_REQUEST,
            format!("item_lookup '{other}' is not known (use lean or geojsonsearch)"),
        )),
    }
}

/// Where a map tile samples its outline.
pub(super) fn tile_grid(scale: Option<u32>, pq: &ParsedQuery) -> Option<SampleGrid> {
    let side = scale.map_or(pq.tile_size, |s| s.saturating_mul(256));
    SampleGrid::for_image(side, side, true)
}

/// Where a `bbox` or `feature` image samples its box. `None` when the size follows the
/// data's own resolution, which is not known before the items are.
pub(super) fn part_grid(size: PartSize, bbox: [f64; 4]) -> Option<SampleGrid> {
    let ratio = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0]);
    if !(ratio.is_finite() && ratio > 0.0) {
        return None;
    }
    // rio-tiler takes the ratio from whole pixel counts; the box's own is that but for
    // rounding, which must not tip a size over to the next pixel.
    let scaled = |side: u32, by: f64| (f64::from(side) * by - 1e-6).ceil().clamp(1.0, f64::from(u32::MAX)) as u32;
    let (width, height) = match size {
        PartSize::Exact(w, h) | PartSize::Query { width: Some(w), height: Some(h), .. } => (w, h),
        PartSize::Query { width: Some(w), .. } => (w, scaled(w, ratio)),
        PartSize::Query { height: Some(h), .. } => (scaled(h, 1.0 / ratio), h),
        PartSize::Query { max_size: Some(m), .. } if ratio > 1.0 => (scaled(m, 1.0 / ratio), m),
        PartSize::Query { max_size: Some(m), .. } => (m, scaled(m, ratio)),
        PartSize::Query { .. } => return None,
    };
    SampleGrid::for_image(width, height, false)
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
/// What a tile request asks of the items, beyond the search itself.
/// One entry of `assets`: a name and, after a `|`, TiTiler's options for that asset.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct AssetSpec {
    pub(super) name: String,
    /// `bidx=1,2`: the bands to take, counted from one.
    pub(super) indexes: Option<Vec<u16>>,
    /// `expression=b1*2`: band math over this asset's own bands. It wins over `bidx`.
    pub(super) expression: Option<String>,
}

/// `assets=red`, `assets=visual|bidx=3,2,1`, `assets=red|expression=b1*2`, each `assets`
/// parameter being one asset. As in TiTiler an option is `key=value`, and the keys it does
/// not know are passed over. An entry without options may still list several names with
/// commas, which the other routes of this server take.
pub(super) fn parse_assets(pairs: &[(String, String)]) -> Result<Vec<AssetSpec>, Resp> {
    let bad = |msg: &str| invalid_param("query", "assets", format!("Value error, {msg}"));
    pairs
        .iter()
        .filter(|(k, _)| k == "assets")
        .flat_map(|(_, v)| {
            let whole = v.contains('|');
            v.split(move |c| c == ',' && !whole).filter(|part| !part.is_empty())
        })
        .map(|entry| {
            let (name, options) = entry.split_once('|').map_or((entry, None), |(n, o)| (n, Some(o)));
            if name.is_empty() {
                return Err(detail(StatusCode::BAD_REQUEST, "an asset has no name"));
            }
            let mut spec = AssetSpec { name: name.to_string(), indexes: None, expression: None };
            for option in options.into_iter().flat_map(|o| o.split('|')) {
                let (key, value) = option
                    .split_once('=')
                    .ok_or_else(|| bad("not enough values to unpack (expected 2, got 1)"))?;
                match key {
                    "bidx" => {
                        // Bands are counted from one.
                        let indexes: Option<Vec<u16>> =
                            value.split(',').map(|i| i.parse().ok().filter(|b| *b > 0)).collect();
                        spec.indexes = Some(indexes.ok_or_else(|| {
                            bad(&format!("invalid literal for int() with base 10: '{value}'"))
                        })?);
                    }
                    "expression" => spec.expression = Some(value.to_string()),
                    _ => {}
                }
            }
            Ok(spec)
        })
        .collect()
}

/// The bands each `assets` entry chooses, in [`parse_assets`]'s order: its own `|bidx=` or
/// `|indexes=` (the last of them), else what `asset_bidx=name|...` gives its asset, as the
/// shared parser reads them. `None` for every band.
pub(super) fn entry_selections(pairs: &[(String, String)]) -> Vec<Option<Vec<u16>>> {
    let by_name: Vec<(String, Vec<u16>)> = pairs
        .iter()
        .filter(|(k, _)| k == "asset_bidx")
        .filter_map(|(_, v)| {
            let (name, bands) = v.split_once('|')?;
            Some((name.trim().to_string(), bands.split(',').filter_map(|b| b.trim().parse().ok()).collect()))
        })
        .collect();
    pairs
        .iter()
        .filter(|(k, _)| k == "assets")
        .flat_map(|(_, v)| {
            let whole = v.contains('|');
            v.split(move |c| c == ',' && !whole).filter(|part| !part.is_empty())
        })
        .map(|entry| {
            let mut options = entry.split('|');
            let name = options.next().unwrap_or_default();
            let own = options
                .filter_map(|o| o.strip_prefix("bidx=").or_else(|| o.strip_prefix("indexes=")))
                .next_back()
                .map(|bands| bands.split(',').filter_map(|b| b.trim().parse().ok()).collect::<Vec<u16>>());
            own.or_else(|| {
                let of_it: Vec<u16> = by_name.iter().filter(|(n, _)| n == name).flat_map(|(_, b)| b.clone()).collect();
                (!of_it.is_empty()).then_some(of_it)
            })
        })
        .collect()
}

/// What an asset gives to the stacked bands of an item.
pub(super) enum AssetBands {
    /// These of its bands, counted from zero.
    Pick(Vec<usize>),
    /// The results of band math over its own bands.
    Math(Program),
}

/// The bands an asset with `bands` bands contributes, and how TiTiler describes them:
/// `visual_b3` for a band, the expression after the asset's name for band math, and the
/// bare name with `asset_as_band`, which only single-band assets can be used with.
pub(super) fn asset_bands(spec: &AssetSpec, bands: usize, as_band: bool) -> Result<(AssetBands, Vec<String>), String> {
    let (out, mut descriptions) = if let Some(expression) = &spec.expression {
        let program = Program::parse(expression, bands)?;
        let descriptions: Vec<String> =
            program.sources().map(|part| format!("{}_{part}", spec.name)).collect();
        (AssetBands::Math(program), descriptions)
    } else {
        let picked: Vec<usize> = match &spec.indexes {
            None => (0..bands).collect(),
            Some(indexes) => indexes
                .iter()
                .map(|&i| {
                    usize::from(i).checked_sub(1).filter(|i| *i < bands).ok_or_else(|| {
                        let known: Vec<String> = (1..=bands).map(|b| b.to_string()).collect();
                        let tail = if bands == 1 { "," } else { "" };
                        format!("band index {i} out of range (not in ({}{tail}))", known.join(", "))
                    })
                })
                .collect::<Result<_, _>>()?,
        };
        let descriptions = picked.iter().map(|i| format!("{}_b{}", spec.name, i + 1)).collect();
        (AssetBands::Pick(picked), descriptions)
    };
    if as_band {
        if descriptions.len() != 1 {
            return Err("Can't use `asset_as_band` for multibands asset".into());
        }
        descriptions = vec![spec.name.clone()];
    }
    Ok((out, descriptions))
}

impl AssetBands {
    /// The contribution for whole planes, one per band of the asset.
    pub(super) fn planes(&self, bands: &[Vec<f32>]) -> Vec<Vec<f64>> {
        match self {
            AssetBands::Pick(picked) => {
                picked.iter().map(|&i| bands[i].iter().map(|v| f64::from(*v)).collect()).collect()
            }
            AssetBands::Math(program) => {
                let len = bands.first().map_or(0, Vec::len);
                let mut out = vec![Vec::with_capacity(len); program.len()];
                let mut pixel = vec![0f64; bands.len()];
                for i in 0..len {
                    // A pixel with no band at all, which is most of an empty tile, has
                    // no result either: nothing is worked out for it.
                    let mut any = false;
                    for (value, band) in pixel.iter_mut().zip(bands) {
                        *value = f64::from(band[i]);
                        any |= !band[i].is_nan();
                    }
                    for (part, plane) in out.iter_mut().enumerate() {
                        let v = if any { program.eval(part, &pixel) } else { f64::NAN };
                        plane.push(if v.is_finite() { v } else { f64::NAN });
                    }
                }
                out
            }
        }
    }

    /// The contribution for one pixel, given every band of the asset there. A band with
    /// no value is NaN, and so is band math that does not come out finite.
    pub(super) fn pixel(&self, bands: &[f64], out: &mut Vec<f64>) {
        match self {
            AssetBands::Pick(picked) => out.extend(picked.iter().map(|&i| bands[i])),
            AssetBands::Math(program) => out.extend((0..program.len()).map(|part| {
                let v = program.eval(part, bands);
                if v.is_finite() { v } else { f64::NAN }
            })),
        }
    }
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

/// The most a `median` may hold of its scenes at once.
pub(super) const MAX_HELD_BYTES: usize = 256 * 1024 * 1024;

/// The most a pixel selection may work in, beside the scenes it reads.
pub(super) const MAX_WORKING_BYTES: usize = 512 * 1024 * 1024;

/// Refuse a pixel selection over more bands and pixels than it may work in.
/// A fold for a pixel selection, refused before anything is read when holding every scene
/// or working through them would take too much.
pub(super) fn fold_within_limits<T: cogzilla_catalog::pixel_selection::Sample>(
    method: Selection,
    quality_expr: Option<&str>,
    scenes: usize,
    bands: usize,
    pixels: usize,
    integer: bool,
    of_a_tile: bool,
) -> Result<Fold<T>, EngineError> {
    let name = method.name();
    if Fold::<T>::held_bytes(method, scenes, bands, pixels) > MAX_HELD_BYTES {
        return Err(EngineError::BadRequest(if of_a_tile {
            format!("{scenes} items are too many for pixel_selection={name} at this tile size; narrow the search or lower items_limit")
        } else {
            format!("{scenes} items are too many for pixel_selection={name} at this size; narrow the search, lower items_limit or pass max_size")
        }));
    }
    check_working_bytes(Fold::<T>::working_bytes(method, bands, pixels))?;
    Fold::new(method, bands, pixels, integer)
        .with_quality_expr(quality_expr)
        .map_err(Into::into)
}

pub(super) fn check_working_bytes(bytes: usize) -> Result<(), EngineError> {
    if bytes > MAX_WORKING_BYTES {
        return Err(EngineError::BadRequest(
            "the image is too large for this pixel_selection; pass max_size, or width and height".into(),
        ));
    }
    Ok(())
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

/// Whether the shared parser's complaint is about something these routes read for
/// themselves and answer for: `reproject`, whose methods are checked here, and
/// `asset_as_band`, `histogram_bins` and the options of `assets`, which get a 422.
pub(super) fn own_error(e: &str) -> bool {
    // The selection is read here, and one nobody has is a 422 as titiler-pgstac answers it.
    // A `colormap` with nothing in it is passed over.
    if e.starts_with("unsupported pixel_selection") || e.starts_with("invalid colormap=:") {
        return true;
    }
    match error_parameter(e) {
        Some("reproject" | "resampling" | "asset_as_band" | "histogram_bins") => true,
        Some("assets") => e.ends_with("in |bidx="),
        _ => false,
    }
}

/// Whether the shared parser's complaint is about a `width` or `height` it could not read.
/// Routes that take those answer for them themselves, with a 422.
pub(super) fn own_size_error(e: &str) -> bool {
    matches!(error_parameter(e), Some("width" | "height"))
}

/// The parameter one of the shared parser's complaints is about. They read
/// `invalid name=value: why` or `parameter 'name' is not supported by cogzilla`; the name
/// is taken from where it stands, never looked for in the value.
pub(super) fn error_parameter(e: &str) -> Option<&str> {
    if let Some(rest) = e.strip_prefix("invalid ") {
        return rest.split_once('=').map(|(name, _)| name);
    }
    e.strip_prefix("parameter '")?.split_once('\'').map(|(name, _)| name)
}

/// The request's `expression`, under any of the names the shared parser takes for it; as
/// there, the last one given is the one used.
pub(super) fn request_expression(pairs: &[(String, String)]) -> Option<&str> {
    pairs.iter().rev().find(|(k, _)| matches!(k.as_str(), "expression" | "expr" | "index")).map(|(_, v)| v.as_str())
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

/// The largest side of a `bbox` or `feature` image.
pub(super) const MAX_PART_SIDE: u32 = 4096;

/// The `{lon},{lat}` of a path. Without a comma it is no such path; with one, what is
/// not two numbers (spaces around them allowed) is a 422, as in TiTiler.
pub(super) fn point_coords(seg: &str) -> Result<(f64, f64), Resp> {
    let seg = crate::http::percent_decode(seg);
    let (x, y) = seg.split_once(',').ok_or_else(|| detail(StatusCode::NOT_FOUND, "Not Found"))?;
    // Python's `float` reads a number with spaces around it.
    match (x.trim().parse::<f64>(), y.trim().parse::<f64>()) {
        (Ok(x), Ok(y)) if x.is_finite() && y.is_finite() => Ok((x, y)),
        _ => Err(invalid_param("path", "lon,lat", "Input should be two numbers, as lon,lat")),
    }
}

/// The `{width}x{height}[.{format}]` of a path. A zero is a side left to follow the other,
/// or the data's own resolution when both are, as TiTiler has it; `max_size` in the query
/// then bounds it, and only then, as in rio-tiler.
pub(super) fn path_size<'a>(dims: &'a str, pairs: &[(String, String)]) -> Result<(PartSize, Option<&'a str>), Resp> {
    let not_found = || detail(StatusCode::NOT_FOUND, "Not Found");
    let (sides, ext) = match dims.split_once('.') {
        Some((sides, ext)) => (sides, Some(ext)),
        None => (dims, None),
    };
    let (w, h) = sides.split_once('x').ok_or_else(not_found)?;
    let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>()) else {
        return Err(invalid_param("path", "width", "Input should be a valid integer"));
    };
    if w > 4096 || h > 4096 {
        return Err(not_found());
    }
    let size = match (w, h) {
        (0, 0) => {
            let max_size = query_value(pairs, "max_size").and_then(|v| v.parse::<u32>().ok()).filter(|n| *n > 0);
            PartSize::Query { max_size, width: None, height: None }
        }
        (w, 0) => PartSize::Query { max_size: None, width: Some(w), height: None },
        (0, h) => PartSize::Query { max_size: None, width: None, height: Some(h) },
        (w, h) => PartSize::Exact(w, h),
    };
    Ok((size, ext))
}

/// The answer to a format these routes have no name for: a 422, as FastAPI gives for a
/// path that does not fit.
pub(super) fn format_error(ext: Option<&str>) -> Option<Resp> {
    let known = |e: &str| matches!(e, "png" | "npy" | "tif" | "tiff" | "jpeg" | "jpg" | "jp2" | "webp" | "pngraw" | "bin" | "raw" | "f32");
    ext.filter(|e| !e.is_empty() && !known(e))
        .map(|_| invalid_param("path", "format", "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'"))
}

/// The size asked for a `bbox` or `feature` image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PartSize {
    /// `{width}x{height}` in the path.
    Exact(u32, u32),
    /// From the query string; whatever is missing follows the data's own resolution.
    Query { max_size: Option<u32>, width: Option<u32>, height: Option<u32> },
}

pub(super) fn part_size_from_query(pairs: &[(String, String)]) -> Result<PartSize, Resp> {
    let int = |name: &str| -> Result<Option<u32>, Resp> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => v
                .parse::<u32>()
                .ok()
                .filter(|n| *n > 0)
                .map(Some)
                .ok_or_else(|| invalid_param("query", name, "Input should be a valid integer")),
        }
    };
    let (width, height) = (int("width")?, int("height")?);
    // As in rio-tiler, `max_size` is ignored once a width or a height is given.
    let max_size = if width.is_some() || height.is_some() { None } else { int("max_size")? };
    Ok(PartSize::Query { max_size, width, height })
}

/// Output size of a part of a raster, by rio-tiler's rules. `res` is the raster's
/// resolution in the output coordinate system.
pub(super) fn part_dims(size: PartSize, bbox: [f64; 4], res: f64) -> (u64, u64) {
    let native_w = ((bbox[2] - bbox[0]) / res).round().max(1.0);
    let native_h = ((bbox[3] - bbox[1]) / res).round().max(1.0);
    let ratio = native_h / native_w;
    let (w, h) = match size {
        PartSize::Exact(w, h) => (f64::from(w), f64::from(h)),
        PartSize::Query { width: Some(w), height: Some(h), .. } => (f64::from(w), f64::from(h)),
        PartSize::Query { width: Some(w), .. } => (f64::from(w), (f64::from(w) * ratio).ceil()),
        PartSize::Query { height: Some(h), .. } => ((f64::from(h) / ratio).ceil(), f64::from(h)),
        PartSize::Query { max_size: Some(m), .. } if native_w.max(native_h) >= f64::from(m) => {
            if ratio > 1.0 {
                ((f64::from(m) / ratio).ceil(), f64::from(m))
            } else {
                (f64::from(m), (f64::from(m) * ratio).ceil())
            }
        }
        PartSize::Query { .. } => (native_w, native_h),
    };
    (w.max(1.0) as u64, h.max(1.0) as u64)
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

/// Whether samples of this kind can hold `named`. GDAL refuses a no-data value they
/// cannot; a fraction among whole numbers it takes, and no sample is ever equal to it.
pub(super) fn nodata_fits(named: f32, kind: cogzilla_raster::SampleType) -> bool {
    use cogzilla_raster::SampleType as T;
    let named = f64::from(named);
    let within = |lo: f64, hi: f64| named >= lo && named <= hi;
    match kind {
        T::Uint8 => within(0.0, f64::from(u8::MAX)),
        T::Int8 => within(f64::from(i8::MIN), f64::from(i8::MAX)),
        T::Uint16 => within(0.0, f64::from(u16::MAX)),
        T::Int16 => within(f64::from(i16::MIN), f64::from(i16::MAX)),
        T::Uint32 => within(0.0, f64::from(u32::MAX)),
        T::Int32 => within(f64::from(i32::MIN), f64::from(i32::MAX)),
        _ => true,
    }
}

