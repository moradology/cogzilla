use super::*;

/// The most pixels one feature's statistics may read.
pub(super) const MAX_STATS_PIXELS: u64 = 8_388_608;
/// The most values, bands times pixels, the statistics of one feature are worked out over.
pub(super) const MAX_STATS_VALUES: u64 = 4 * MAX_STATS_PIXELS;
/// The finest grid the coverage of a feature is worked out on, per side.
pub(super) const MAX_COVER_SIDE: u64 = 65_536;

/// TiTiler's statistics, histogram and `cover_scale` parameters.
pub(super) fn stats_options(pairs: &[(String, String)]) -> Result<(StatsOptions, usize), Resp> {
    let mut opts = StatsOptions::default();
    if let Some(v) = query_value(pairs, "categorical") {
        opts.categorical = parse_bool(v).ok_or_else(|| {
            invalid_param("query", "categorical", "Input should be a valid boolean")
        })?;
    }
    let all = |name: &'static str| pairs.iter().filter(move |(k, _)| k == name).map(|(_, v)| v.as_str());
    for v in all("c") {
        let c = v.parse::<f64>().ok().filter(|c| c.is_finite());
        opts.categories
            .push(c.ok_or_else(|| invalid_param("query", "c", "Input should be a valid number"))?);
    }
    let percentiles: Result<Vec<i64>, Resp> = all("p")
        .map(|v| {
            v.parse::<i64>()
                .ok()
                .filter(|p| (0..=100).contains(p))
                .ok_or_else(|| invalid_param("query", "p", "Input should be a valid integer"))
        })
        .collect();
    let percentiles = percentiles?;
    if !percentiles.is_empty() {
        opts.percentiles = percentiles;
    }
    if let Some(v) = query_value(pairs, "histogram_bins") {
        let bad = || invalid_param("query", "histogram_bins", r"String should match pattern '^\d+(,\d+)*$'");
        // FastAPI's regex requires unsigned integer tokens; delegate range & monotonicity checks to query.rs.
        if !v.split(',').all(|p| p.parse::<u32>().is_ok()) {
            return Err(bad());
        }
        opts.bins = match crate::http::query::parse_histogram_bins_spec(v, 65_536, usize::MAX, false) {
            Ok(crate::http::query::HistogramBinsSpec::Count(n)) => Bins::Count(n),
            Ok(crate::http::query::HistogramBinsSpec::Edges(edges)) => Bins::Edges(edges),
            Err(_) => return Err(bad()),
        };
    }
    if let Some(v) = query_value(pairs, "histogram_range") {
        let range = crate::http::query::parse_histogram_range_strict(v, true).map_err(|_| {
            invalid_param("query", "histogram_range", "Input should be two numbers, the lower one first")
        })?;
        opts.range = Some(range);
    }
    let cover_scale = match query_value(pairs, "cover_scale") {
        None => 10,
        Some(v) => v.parse::<usize>().ok().filter(|n| (1..=1000).contains(n)).ok_or_else(|| {
            invalid_param("query", "cover_scale", "Input should be an integer from 1 to 1000")
        })?,
    };
    Ok((opts, cover_scale))
}

pub(super) struct StatsRequest<'a> {
    pub(super) query: MosaicQuery,
    pub(super) size: PartSize,
    pub(super) opts: StatsOptions,
    pub(super) cover_scale: usize,
    pub(super) expression: Option<&'a str>,
    pub(super) unscale: bool,
    /// A no-data value of the request's own, in the place of each raster's.
    pub(super) nodata: Option<f32>,
    /// Whether the pixels counted are those of a grid in Web Mercator metres (`dst_crs`).
    pub(super) mercator: bool,
    /// Whether the band math is `normalizedIndex`'s, whose values rio-tiler gives as float32.
    pub(super) single: bool,
    /// An algorithm applied to the mosaic's bands before they are counted.
    pub(super) algorithm: Option<BandAlgorithm>,
}

/// The statistics of one feature and the items they were read from, or `None` when the
/// search has nothing under the feature.
pub(super) async fn feature_statistics(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    feature: &Value,
    req: &StatsRequest<'_>,
) -> Result<Option<(Value, Vec<String>)>, Resp> {
    let (mask, bbox) = PolygonMask::from_geojson(&polygons_of_collection(feature)).map_err(|e| engine_error(&e.into()))?;
    // As in titiler-pgstac, the items are those of the feature's bounding box. Each raster
    // is read on a grid of its own, which no one set of sample points stands for, so the
    // numbers come from pgSTAC's list unless the request asks for the lean one.
    let names: Vec<String> = req.query.assets.iter().map(|a| a.name.clone()).collect();
    let lookup = if req.query.lookup == Lookup::Lean { Lookup::Lean } else { Lookup::Reference };
    // The lean lookup samples a grid in degrees; one in metres is other pixel centres.
    let sampled = if req.mercator { None } else { part_grid(req.size, bbox) };
    let search_box = bbox_polygon(bbox);
    // From here the box and the shape are in the system the pixels are counted in.
    let on_grid = |lon: f64, lat: f64| if req.mercator { lonlat_deg_to_mercator(lon, lat) } else { (lon, lat) };
    let bbox = {
        let ((w, s), (e, n)) = (on_grid(bbox[0], bbox[1]), on_grid(bbox[2], bbox[3]));
        [w, s, e, n]
    };
    if bbox.iter().any(|c| !c.is_finite()) {
        return Err(detail(StatusCode::BAD_REQUEST, "the feature reaches past the edge of Web Mercator, 85.05 degrees north or south"));
    }
    let mercator = req.mercator;
    let items = pixel_items(ctx, pg, &search_box, hash, req.query.limits, &names, sampled, lookup)
        .await
        .map_err(|e| db_error(&e))?;
    if items.is_empty() {
        return Ok(None);
    }
    let mut scenes: Vec<(String, Vec<String>)> = Vec::with_capacity(items.len().min(MAX_SCENES_PER_TILE));
    let assets = &req.query.assets;
    for item in items.iter().take(MAX_SCENES_PER_TILE) {
        let hrefs = asset_hrefs(item, assets.iter().map(|asset| asset.name.as_str()))?;
        scenes.push((item_name(item), hrefs));
    }

    let engine = ctx.engine;
    let computed: Result<Option<(Value, Vec<String>)>, EngineError> = async {
        // The mosaic: one plane per band, a pixel nothing has filled yet being NaN.
        let mut canvas: Vec<Vec<f64>> = Vec::new();
        let mut descriptions: Vec<String> = Vec::new();
        let mut program: Option<Program> = None;
        let mut program_bands = 0;
        // Whether the mosaic holds its rasters' own whole numbers, which an algorithm keeps.
        let mut whole = false;
        let mut used: Vec<String> = Vec::new();
        let (mut width, mut height, mut bounds) = (0usize, 0usize, bbox);
        // With a pixel selection other than `first`, every scene's bands go through this
        // and nothing stops the reading early.
        let mut fold: Option<Fold<f64>> = None;
        let scene_count = scenes.len();
        let pad = req.algorithm.as_ref().map_or(0, BandAlgorithm::buffer);
        for (name, hrefs) in scenes {
            let mut cogs = Vec::with_capacity(hrefs.len());
            for href in &hrefs {
                cogs.push(engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, req.nodata))?);
            }
            let mut planes: Vec<Vec<f64>> = Vec::new();
            let mut names: Vec<String> = Vec::new();
            let mut missing = false;
            'assets: for (asset, cog) in assets.iter().zip(&cogs) {
                // As rio-tiler does, every raster is read on its own grid: the feature's box
                // grown to whole pixels of the raster as GDAL would warp it to WGS84. The
                // first one read sets the size of the result.
                let crs = engine.get_or_build_crs(cog)?;
                let grid = warped_grid(&crs, cog, mercator).ok_or_else(|| {
                    EngineError::BadRequest(format!("cannot place asset '{}' in WGS84", asset.name))
                })?;
                let own_bounds = grid.align(bbox);
                let own = PartSize::Query { max_size: None, width: None, height: None };
                let native = part_dims(own, own_bounds, grid.res);
                let (w, h) = part_dims(req.size, own_bounds, grid.res);
                // An algorithm that looks at a pixel's neighbours is given `pad` pixels more on
                // every side, and takes them off after.
                let (own_bounds, native, w, h) = if pad > 0 {
                    let (span_x, span_y) = (own_bounds[2] - own_bounds[0], own_bounds[3] - own_bounds[1]);
                    let (grow_x, grow_y) = (pad as f64 * span_x / w as f64, pad as f64 * span_y / h as f64);
                    let grown = [own_bounds[0] - grow_x, own_bounds[1] - grow_y, own_bounds[2] + grow_x, own_bounds[3] + grow_y];
                    let more = |n: u64, grow: f64, span: f64| n + 2 * (grow / (span / n as f64)).round() as u64;
                    (grown, (more(native.0, grow_x, span_x), more(native.1, grow_y, span_y)), w + 2 * pad as u64, h + 2 * pad as u64)
                } else {
                    (own_bounds, native, w, h)
                };
                if w * h > MAX_STATS_PIXELS || w.max(h) * req.cover_scale as u64 > MAX_COVER_SIDE {
                    return Err(EngineError::BadRequest(format!(
                        "the feature would be read at {w}x{h} pixels with cover_scale {}; pass max_size, or width and height",
                        req.cover_scale
                    )));
                }
                let size = (w as usize, h as usize);
                if width == 0 {
                    (width, height, bounds) = (size.0, size.1, own_bounds);
                }
                // As on tiles: `resampling` for a source already in the output's projection,
                // `reproject` for one that has to be warped into it.
                let resample = match crs {
                    CrsModel::Geographic if !mercator => req.query.resampling,
                    CrsModel::Epsg3857 if mercator => req.query.resampling,
                    _ => req.query.reproject,
                };
                // GDAL takes another road when only some of a raster's bands are read.
                let all = usize::from(cog.index.full_res().samples_per_pixel);
                let path = match &asset.indexes {
                    Some(indexes) if asset.expression.is_none() && indexes.len() != all => WarpPath::Blocks,
                    _ => WarpPath::Direct,
                };
                let read = if resample == ResampleMode::Nearest {
                    warp_nearest(engine, cog, &crs, own_bounds, mercator, size, native, path, req.unscale, true, &[], false, req.nodata).await
                } else {
                    let every: Vec<u16> = (1..=cog.index.full_res().samples_per_pixel).collect();
                    resampled_planes(engine, cog, own_bounds, mercator, size, &every, None, resample, req.unscale, req.nodata)
                        .await
                        .map(|planes| in_raster_type(planes, cog.index.full_res().sample_type, req.unscale))
                };
                match read {
                    Ok(read) => {
                        let (plan, described) = asset_bands(asset, read.len(), req.query.asset_as_band)
                            .map_err(EngineError::BadRequest)?;
                        let read: Vec<Vec<f32>> =
                            read.into_iter().map(|p| resize_nearest(p, size, (width, height))).collect();
                        planes.extend(plan.planes(&read));
                        names.extend(described);
                    }
                    // The item's footprint meets the box but this raster does not.
                    Err(EngineError::NotFound(_)) => {
                        missing = true;
                        break 'assets;
                    }
                    Err(e) => return Err(e),
                }
            }
            if missing {
                continue;
            }
            if canvas.is_empty() {
                if let Some(expression) = req.expression {
                    let parsed = Program::parse(expression, planes.len()).map_err(EngineError::BadRequest)?;
                    program_bands = planes.len();
                    descriptions = parsed.describe(&names);
                    program = Some(parsed);
                } else {
                    descriptions = names;
                }
                // The pixel limit is each raster's; with many bands it is their sum that is held.
                let bands = planes.len().max(descriptions.len()) as u64;
                if bands * (width * height) as u64 > MAX_STATS_VALUES {
                    return Err(EngineError::BadRequest(format!(
                        "{bands} bands at {width}x{height} pixels are too many to hold; pass max_size, or width and height"
                    )));
                }
                canvas = vec![vec![f64::NAN; width * height]; descriptions.len()];
                whole = !req.unscale
                    && assets.iter().all(|a| a.expression.is_none())
                    && !matches!(cogs[0].index.full_res().sample_type, SampleType::Float32 | SampleType::Float64);
                if let Some(method) = req.query.selection {
                    // The last band decides and is left out: alone, it would leave nothing.
                    if method.by_last_band() && canvas.len() < 2 {
                        return Err(EngineError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    // Whole numbers when the values are the first raster's own, or band math
                    // over them that numexpr keeps whole (`b1*2`, not `b1/2`).
                    let integer = program.as_ref().is_none_or(|p| p.kind() == Kind::Whole)
                        && !req.unscale
                        && assets.iter().all(|a| a.expression.is_none())
                        && !matches!(cogs[0].index.full_res().sample_type, SampleType::Float32 | SampleType::Float64);
                    let new = fold_within_limits::<f64>(
                        method,
                        req.query.quality_expr.as_deref(),
                        scene_count,
                        canvas.len(),
                        width * height,
                        integer,
                        false,
                    )?;
                    fold = Some(new.absent_as(req.nodata.map_or(0.0, f64::from)));
                }
            }
            // The expression was read for the first item's bands; an item with another number
            // of them has no band for it to name.
            if program.is_some() && planes.len() != program_bands {
                return Err(EngineError::BadRequest(
                    "the items under the feature do not have the same number of bands".into(),
                ));
            }
            // The request's band math over this item's bands, or the bands as they are.
            let bands: Vec<Vec<f64>> = match &program {
                Some(program) => {
                    // With `first`, only what the mosaic still lacks is worked out.
                    let mut bands = if fold.is_some() { vec![vec![f64::NAN; width * height]; canvas.len()] } else { canvas.clone() };
                    let mut pixel = vec![0f64; planes.len()];
                    for i in 0..width * height {
                        if bands.iter().all(|band| !band[i].is_nan()) {
                            continue;
                        }
                        for (value, plane) in pixel.iter_mut().zip(&planes) {
                            *value = plane[i];
                        }
                        for (part, band) in bands.iter_mut().enumerate() {
                            if band[i].is_nan() {
                                let v = program.eval(part, &pixel);
                                if v.is_finite() {
                                    band[i] = if req.single {
                                        f64::from(cogzilla_kernel::band_math_nan_to_num(v as f32))
                                    } else {
                                        v
                                    };
                                }
                            }
                        }
                    }
                    bands
                }
                None => {
                    if planes.len() != canvas.len() {
                        return Err(EngineError::BadRequest(
                            "the items under the feature do not have the same number of bands".into(),
                        ));
                    }
                    planes
                }
            };
            if let Some(fold) = &mut fold {
                fold.add(bands.iter().flatten().map(|v| if v.is_finite() { *v } else { f64::NAN }));
                used.push(name);
                continue;
            }
            for (band, plane) in canvas.iter_mut().zip(&bands) {
                for (dst, src) in band.iter_mut().zip(plane) {
                    if dst.is_nan() && src.is_finite() {
                        *dst = *src;
                    }
                }
            }
            used.push(name);
            if canvas.iter().all(|band| band.iter().all(|v| !v.is_nan())) {
                break;
            }
        }
        if canvas.is_empty() {
            return Ok(None);
        }
        if let Some(selected) = fold.and_then(Fold::finish) {
            // Comparisons are bools in numpy, which a mean or a median is cast back to: true
            // where it is not 0. A whole number cast back has no sign at 0 (-0.5 is 0).
            let bools = program.as_ref().is_some_and(|p| p.kind() == Kind::Bool);
            let cast = |v: f64| if bools && v.is_finite() { f64::from(u8::from(v != 0.0)) } else { v + 0.0 };
            // `count` leaves one band, described as the first.
            canvas = selected.values.chunks(width * height).map(|band| band.iter().map(|&v| cast(v)).collect()).collect();
            descriptions.truncate(selected.bands);
        }
        if let Some(algorithm) = &req.algorithm {
            // Band math over whole numbers that leaves whole numbers (numexpr's integer
            // arithmetic) keeps the raster's type, which `grayscale` comes back to.
            let whole = whole && (program.is_none() || canvas.iter().flatten().all(|v| v.is_nan() || v.fract() == 0.0));
            let mut pixel = ((bounds[2] - bounds[0]) / width as f64, (bounds[3] - bounds[1]) / height as f64);
            if algorithm.uses_ground_meters() {
                if !mercator {
                    let (mx, my) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bounds[1] + bounds[3]));
                    pixel = (pixel.0 * mx, pixel.1 * my);
                } else {
                    let c = cogzilla_proj::mercator_cos_lat(0.5 * (bounds[1] + bounds[3]));
                    pixel = (pixel.0 * c, pixel.1 * c);
                }
            }
            // rio-tiler's feature image is masked outside the shape, and a gradient beside the
            // mask is masked too: the shape is burned on the grid before them. A `buffer` is
            // there to give the pixels on the edge real neighbours (titiler-pgstac fails with
            // one, its coverage the size of the uncropped image), so with one the gradient is
            // taken over everything read and only the statistics keep to the shape.
            if algorithm.looks_around() && pad == 0 {
                let shape = rings_on_grid(&mask, bounds, (width, height), mercator);
                let inside = zonal::shape_cover_counts(&shape, width, height, 1).map_err(EngineError::BadRequest)?;
                for band in &mut canvas {
                    for (v, hit) in band.iter_mut().zip(&inside) {
                        if *hit == 0 {
                            *v = f64::NAN;
                        }
                    }
                }
            }
            let (bands, described) = algorithm.apply(canvas, whole, width, pixel).map_err(EngineError::BadRequest)?;
            canvas = bands;
            if pad > 0 {
                (width, height) = (width - 2 * pad, height - 2 * pad);
                bounds = [bounds[0] + pad as f64 * pixel.0, bounds[1] + pad as f64 * pixel.1, bounds[2] - pad as f64 * pixel.0, bounds[3] - pad as f64 * pixel.1];
            }
            // `cast`, `ceil` and `floor` keep the bands' own descriptions.
            if !described.is_empty() {
                descriptions = described;
            }
        }

        // The polygon on the image's grid: once for the mask, once finer for the coverage.
        let rings = rings_on_grid(&mask, bounds, (width, height), mercator);
        let (opts, cover_scale, single) = (req.opts.clone(), req.cover_scale, req.single);
        let stats = engine
            .store
            .run_heavy_cpu(move || {
                let inside = zonal::shape_cover_counts(&rings, width, height, 1).map_err(EngineError::BadRequest)?;
                let cells = (cover_scale * cover_scale) as f32;
                let coverage: Vec<f32> = zonal::shape_cover_counts(&rings, width, height, cover_scale)
                    .map_err(EngineError::BadRequest)?
                    .iter()
                    .map(|c| *c as f32 / cells)
                    .collect();
                let mut out = serde_json::Map::new();
                for (n, (band, description)) in canvas.iter_mut().zip(&descriptions).enumerate() {
                    for (v, hit) in band.iter_mut().zip(&inside) {
                        if *hit == 0 {
                            *v = f64::NAN;
                        }
                    }
                    let stats = if single {
                        zonal::band_statistics(band, &coverage, description, &float32_bins(&opts, band))
                    } else {
                        zonal::band_statistics(band, &coverage, description, &opts)
                    };
                    out.insert(format!("b{}", n + 1), stats);
                }
                Ok::<_, EngineError>(Value::Object(out))
            })
            .await??;
        Ok(Some((stats, used)))
    }
    .await;
    computed.map_err(|e| engine_error(&e))
}

/// The histogram options for a float32 band, with its bin edges as numpy's `histogram`
/// makes them and counts against them. Between the band's own least and greatest values
/// (float32 both), `linspace` works in float32: the step is their difference over the count,
/// each edge the step times its index plus the first, the last set to the greatest. Between a
/// range given in the request (Python floats) it works in double precision and casts each
/// edge to float32. Bins given as edges, and a band of one value, are left as they are.
pub(super) fn float32_bins(opts: &StatsOptions, band: &[f64]) -> StatsOptions {
    let mut out = opts.clone();
    let zonal::Bins::Count(count) = opts.bins else { return out };
    if count == 0 {
        return out;
    }
    let edges: Vec<f64> = match opts.range {
        Some((lo, hi)) => (0..=count).map(|i| f64::from((lo + (hi - lo) * i as f64 / count as f64) as f32)).collect(),
        None => {
            let (lo, hi) = band
                .iter()
                .filter(|v| v.is_finite())
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v as f32), hi.max(v as f32)));
            if lo >= hi || lo.is_nan() || hi.is_nan() {
                return out;
            }
            let step = (hi - lo) / count as f32;
            (0..=count).map(|i| f64::from(if i == count { hi } else { i as f32 * step + lo })).collect()
        }
    };
    out.bins = zonal::Bins::Edges(edges);
    out
}

/// `POST {base}/statistics`: statistics of the mosaic under each feature of a GeoJSON
/// Feature or FeatureCollection, added to the feature's properties with the items used.
pub(super) async fn mosaic_statistics(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    body: Option<&Bytes>,
    as_posted: Option<&Bytes>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    // Read here; the shared parser does not know them on this route.
    const OWN: [&str; 10] = [
        "width", "height", "categorical", "c", "p", "histogram_bins", "histogram_range", "cover_scale",
        // Statistics have no colours: titiler-pgstac passes these over, whatever they hold.
        "colormap", "colormap_name",
    ];
    pq.errors.retain(|e| !error_parameter(e).is_some_and(|name| OWN.contains(&name)));
    let uncoloured: Vec<(String, String)> =
        pairs.iter().filter(|(k, _)| !matches!(k.as_str(), "colormap" | "colormap_name")).cloned().collect();
    let query = match check_mosaic_query(&pq, &uncoloured) {
        Ok(q) => q,
        Err(r) => return r,
    };
    if let Err(r) = check_coord_crs(&pq, pairs) {
        return r;
    }
    // The pixels counted are those of a grid in `dst_crs`: degrees, or Web Mercator metres.
    let mercator = match drawn_in_mercator(pairs, false) {
        Ok(mercator) => mercator,
        Err(r) => return r,
    };
    // `normalizedIndex` is rio-tiler's band math of the first two bands, written as it
    // describes it; the other algorithms are applied to the mosaic's bands
    // (`BandAlgorithm`), as titiler-pgstac's `post_process` applies them.
    let mut algorithm = None;
    let index_math = match query_value(pairs, "algorithm").map(str::to_ascii_lowercase).as_deref() {
        None => None,
        Some("normalizedindex") if query_value(pairs, "expression").is_none() => Some("(b2 - b1) / (b2 + b1)"),
        Some(name) => match BandAlgorithm::parse(name, query_value(pairs, "algorithm_params")) {
            Ok(Some(a)) => {
                algorithm = Some(a);
                None
            }
            Ok(None) => {
                return detail(
                    StatusCode::BAD_REQUEST,
                    format!("algorithm '{name}' is not supported on statistics routes (normalizedIndex is not with `expression`)"),
                );
            }
            Err(msg) => return detail(StatusCode::BAD_REQUEST, msg),
        },
    };
    let size = match part_size_from_query(pairs) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let (opts, cover_scale) = match stats_options(pairs) {
        Ok(o) => o,
        Err(r) => return r,
    };
    let bad_body = || invalid_param("body", "body", "Input should be a GeoJSON Feature or FeatureCollection");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
        return bad_body();
    };
    let is_feature = |v: &Value| v.get("type").and_then(Value::as_str) == Some("Feature") && v.get("geometry").is_some();
    let (features, single): (Vec<Value>, bool) = match geojson.get("type").and_then(Value::as_str) {
        Some("Feature") if is_feature(&geojson) => (vec![geojson], true),
        Some("FeatureCollection") => match geojson.get("features").and_then(Value::as_array) {
            Some(list) if list.iter().all(is_feature) => (list.clone(), false),
            _ => return bad_body(),
        },
        _ => return bad_body(),
    };
    let req = StatsRequest {
        query,
        size,
        opts,
        cover_scale,
        expression: index_math.or_else(|| query_value(pairs, "expression")),
        single: index_math.is_some() || algorithm.as_ref().is_some_and(BandAlgorithm::float32),
        algorithm,
        unscale: pq.unscale,
        nodata: pq.nodata,
        mercator,
    };
    // The geometries as they were posted, where the body was in another system than degrees.
    let posted: Vec<Value> = match as_posted.and_then(|b| serde_json::from_slice::<Value>(b).ok()) {
        Some(mut doc) => match doc.get_mut("features").and_then(Value::as_array_mut) {
            Some(list) => list.iter_mut().map(|f| f["geometry"].take()).collect(),
            None => vec![doc["geometry"].take()],
        },
        None => Vec::new(),
    };
    let mut out = Vec::with_capacity(features.len());
    for (nth, feature) in features.iter().enumerate() {
        let (stats, used) = match feature_statistics(ctx, pg, hash, feature, &req).await {
            Ok(Some(found)) => found,
            Ok(None) => return no_content(),
            Err(r) => return r,
        };
        // TiTiler's order: the statistics, the feature's own properties, the items used.
        let mut properties = serde_json::Map::new();
        properties.insert("statistics".into(), stats);
        for (k, v) in feature.get("properties").and_then(Value::as_object).into_iter().flatten() {
            if k != "statistics" && k != "used_assets" {
                properties.insert(k.clone(), v.clone());
            }
        }
        // An item's statistics are of the item: titiler-pgstac lists no items there.
        if ctx.only.is_none() {
            properties.insert("used_assets".into(), json!(used));
        }
        let mut one = serde_json::Map::new();
        one.insert("type".into(), json!("Feature"));
        one.insert("geometry".into(), posted.get(nth).unwrap_or(&feature["geometry"]).clone());
        one.insert("properties".into(), Value::Object(properties));
        for key in ["id", "bbox"] {
            if let Some(v) = feature.get(key).filter(|v| !v.is_null()) {
                one.insert(key.into(), v.clone());
            }
        }
        out.push(Value::Object(one));
    }
    let doc = if single {
        out.pop().unwrap_or(Value::Null)
    } else {
        json!({ "type": "FeatureCollection", "features": out })
    };
    let mut resp = json_resp(StatusCode::OK, &doc);
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"));
    resp
}

