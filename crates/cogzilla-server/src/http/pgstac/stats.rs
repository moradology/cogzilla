use super::*;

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
        let params = StatsPlanesParams {
            assets,
            asset_as_band: req.query.asset_as_band,
            resampling: req.query.resampling,
            reproject: req.query.reproject,
            selection: req.query.selection,
            quality_expr: req.query.quality_expr.as_deref(),
            size: req.size,
            bbox,
            mercator,
            expression: req.expression,
            single: req.single,
            algorithm: req.algorithm.as_ref(),
            unscale: req.unscale,
            nodata: req.nodata,
            cover_scale: req.cover_scale,
        };
        let Some(mut planes) =
            compute_feature_stats_planes(&engine.tiler, scenes, &mask, &params, burn_polygon_counts)
                .await?
        else {
            return Ok(None);
        };
        let (width, height) = (planes.width, planes.height);
        let rings = rings_on_grid(&mask, planes.bounds, (width, height), mercator);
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
                for (n, (band, description)) in planes.canvas.iter_mut().zip(&planes.descriptions).enumerate() {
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
        Ok(Some((stats, planes.used)))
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
    let (features, single) = match parse_feature_or_fc(body.map(Bytes::as_ref)) {
        Ok(v) => v,
        Err(e) => return param_error(e),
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
    let posted = extract_posted_geometries(as_posted.map(Bytes::as_ref));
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

