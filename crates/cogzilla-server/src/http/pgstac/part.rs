use super::*;

/// `GET {base}/bbox/...` and `POST {base}/feature...`: one image of the mosaic over a box
/// in WGS84, optionally clipped to a polygon. Items are drawn in the search's order, each
/// filling the pixels the ones before it left empty.
#[allow(clippy::too_many_arguments)]
pub(super) async fn part_image(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    geometry: &Value,
    bbox: [f64; 4],
    mask: Option<&PolygonMask>,
    size: PartSize,
    ext: Option<&str>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    part_image_of(ctx, pg, hash, geometry, None, bbox, mask, size, ext, pq, pairs).await
}

/// [`part_image`], with the items looked up under `searched` when it is given and not
/// under the box: a buffered tile is drawn past its bounds from the items of the tile.
#[allow(clippy::too_many_arguments)]
pub(super) async fn part_image_of(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    geometry: &Value,
    searched: Option<&Value>,
    bbox: [f64; 4],
    mask: Option<&PolygonMask>,
    size: PartSize,
    ext: Option<&str>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    if let Some(resp) = format_error(ext) {
        return resp;
    }
    let index = normalized_index_as_band_math(&mut pq, ext);
    // A GeoTIFF is the array with a place on the ground: made as the array, wrapped at the end.
    // (With `algorithm` no array is written on these routes yet: there it stays the picture.)
    let tiff = matches!(ext.or(pq.format_param.as_deref()), Some("tif" | "tiff")) && pq.algorithm.is_none();
    let ext = if tiff { Some("npy") } else { ext };
    // `width` and `height` are read here; the shared parser does not know them.
    pq.errors.retain(|e| !own_size_error(e));
    let query = match check_mosaic_query(&pq, pairs) {
        Ok(q) => q,
        Err(r) => return r,
    };
    // An image is made from planes, each raster read the way GDAL's nearest-neighbour warp
    // reads it, which is what TiTiler's pixels are. The shared renderer draws the rest:
    // the other resampling methods and the algorithms, where it can.
    let nearest = query.resampling == ResampleMode::Nearest && query.reproject == ResampleMode::Nearest;
    // The renderer's band math knows names and functions that band math over planes does
    // not (`ndvi`, `^`, `max(a, b)`); what only it can read, it draws.
    let planes_can = planes_read_all(&pq, &query);
    // A colour map given as JSON is applied to planes; the renderer on this road has none.
    let custom = match pq.custom_colormap_json.as_deref().map(MosaicColormap::parse).transpose() {
        Ok(map) => map.flatten(),
        Err(e) => return detail(StatusCode::BAD_REQUEST, e),
    };
    // So is a `nodata` of the request's own: the renderer on this road reads the raster's.
    // And a NumPy array, which is written from planes in the data's own type.
    let array = matches!(ext.or(pq.format_param.as_deref()), Some("npy"));
    let planes_needed = wants_planes(&pq, &query) || custom.is_some() || pq.nodata.is_some() || (array && pq.algorithm.is_none());
    let planes_preferred = nearest && pq.algorithm.is_none() && planes_can;
    // The box is given in `coord_crs` and drawn in `dst_crs`, which defaults to `coord_crs`.
    // Supports WGS84 (EPSG:4326), Web Mercator (EPSG:3857), and arbitrary projected CRSs (e.g. UTM).
    let (given_crs, given_epsg) = if pq.coord_crs_3857 {
        (CrsModel::Epsg3857, 3857u16)
    } else if let (Some(crs), Some(epsg)) = (pq.coord_crs.clone(), pq.coord_crs_epsg) {
        (crs, epsg)
    } else if let Some(raw) = query_value(pairs, "coord_crs") {
        match crate::http::parse_coord_crs_with_epsg(raw) {
            Ok(pair) => pair,
            Err(_) => {
                return detail(
                    StatusCode::BAD_REQUEST,
                    format!("coord_crs '{}' is not supported on pgSTAC mosaic routes", raw.to_ascii_lowercase()),
                );
            }
        }
    } else {
        (CrsModel::Geographic, 4326u16)
    };
    // `dst_crs` is read as `coord_crs` is, in any of the spellings TiTiler takes.
    let (drawn_crs, drawn_epsg) = match query_value(pairs, "dst_crs") {
        None => (given_crs.clone(), given_epsg),
        Some(dst) => match crate::http::parse_coord_crs_with_epsg(dst) {
            Ok(pair) => pair,
            Err(_) => {
                return detail(
                    StatusCode::BAD_REQUEST,
                    format!("dst_crs '{dst}' is not supported on pgSTAC mosaic routes"),
                );
            }
        },
    };
    let mercator = drawn_epsg == 3857;
    let arbitrary_crs = drawn_epsg != 4326 && drawn_epsg != 3857;
    if arbitrary_crs && custom.is_some() {
        return detail(
            StatusCode::BAD_REQUEST,
            format!("custom JSON colormap is not supported with dst_crs 'epsg:{drawn_epsg}' on pgSTAC mosaic routes"),
        );
    }
    // The request's own band math, before an asset's is put in its place for the renderer.
    let expression = pq.expr_raw.clone();
    let names = if planes_needed && !arbitrary_crs { expression_names(&pq, &query) } else { renderer_assets(&mut pq, &query) };
    let names = match names {
        Ok(names) => names,
        Err(r) => return r,
    };
    if given_epsg != 4326 && mask.is_some() {
        return detail(
            StatusCode::BAD_REQUEST,
            format!("coord_crs 'epsg:{given_epsg}' is not supported for a posted shape (use epsg:4326)"),
        );
    }
    let corners = |bbox: [f64; 4], to: fn(f64, f64) -> (f64, f64)| {
        let ((w, s), (e, n)) = (to(bbox[0], bbox[1]), to(bbox[2], bbox[3]));
        [w, s, e, n]
    };
    let in_degrees = match given_epsg {
        4326 => bbox,
        3857 => corners(bbox, mercator_to_lonlat_deg),
        _ => match crate::http::geo::bbox_to_wgs84(bbox, Some(&given_crs)) {
            Ok(b) => b,
            Err(e) => return engine_error(&e),
        },
    };
    // Web Mercator ends at 85.05 degrees: a box that goes past it has no corner there,
    // and is refused sooner than drawn cut short under its own bounds.
    const MERCATOR_EDGE: f64 = 85.051_128_78;
    if mercator && given_epsg != 3857 && (in_degrees[1] < -MERCATOR_EDGE || in_degrees[3] > MERCATOR_EDGE) {
        return detail(StatusCode::BAD_REQUEST, "the box reaches past the edge of Web Mercator, 85.05 degrees north or south");
    }
    // The box as the picture's grid has it, and as the search is asked about it.
    let bbox = if drawn_epsg == given_epsg {
        bbox
    } else {
        match drawn_epsg {
            4326 => in_degrees,
            3857 => corners(in_degrees, lonlat_deg_to_mercator),
            _ => match crate::http::geo::reproject_wgs84_bounds(in_degrees, &drawn_crs) {
                Ok(b) => b,
                Err(e) => return engine_error(&e),
            },
        }
    };
    if bbox.iter().any(|c| !c.is_finite()) || bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
        // A posted point covers no pixel: nothing to draw, as titiler-pgstac answers it.
        // So does a line along a row or a column of them.
        if mask.is_some() && bbox.iter().all(|c| c.is_finite()) && (bbox[0] == bbox[2] || bbox[1] == bbox[3]) {
            return no_content();
        }
        return detail(StatusCode::BAD_REQUEST, "the box has no area in the coordinate system asked for");
    }
    let own_geometry = (given_epsg != 4326).then(|| bbox_polygon(in_degrees));
    let geometry = searched.or(own_geometry.as_ref()).unwrap_or(geometry);
    // The renderer draws a box in Web Mercator as well as in degrees, but cuts a posted
    // shape out of degrees only.
    if mercator && mask.is_some() && !(planes_can && pq.algorithm.is_none()) {
        return detail(
            StatusCode::BAD_REQUEST,
            "dst_crs 'epsg:3857' is not drawn for a posted shape with `algorithm`, or with band math only the renderer reads",
        );
    }
    // The extension in the path, then `format=`; with neither, the pixels decide.
    let explicit = ext.map(str::to_string).or_else(|| pq.format_param.clone());
    let format = match explicit.as_deref() {
        None => None,
        Some(e) => match parse_ext_format(e, pq.webp_quality, pq.jpeg_quality) {
            Ok(f) => Some(f),
            Err(e) => return engine_error(&e),
        },
    };
    // A NumPy array is written from planes, in the data's own type and with its mask; the
    // renderer's is float32 without one, and bare bytes say nothing of either.
    if matches!(format, Some((OutputFormat::RawF32, _))) {
        return detail(StatusCode::BAD_REQUEST, "bare arrays are not written on pgSTAC bbox and feature routes; ask for `.npy`");
    }
    // A JPEG has no mask to carry the polygon, and TiTiler then writes the whole box as it
    // was read. With `rescale` it does not: rescaling leaves zero wherever the mask is.
    let whole_box = matches!(format, Some((OutputFormat::Jpeg { .. }, _))) && pq.rescale.is_empty();
    let mask = if whole_box { None } else { mask };

    // The lean lookup samples the box as a grid in degrees. A grid in metres is another
    // set of pixel centres, so there pgSTAC's own search lists the items.
    // Nor does it list for a `nodata` of the request's own: it passes over an item whose
    // footprint adds nothing, and such an item's raster may still hold values there.
    let grid = if mercator || arbitrary_crs || pq.nodata.is_some() { None } else { part_grid(size, bbox) };
    let items = match pixel_items(ctx, pg, geometry, hash, query.limits, &names, grid, query.lookup).await {
        Ok(items) => items,
        Err(e) => return db_error(&e),
    };
    if items.is_empty() {
        return no_content();
    }
    let scenes: Result<Vec<Vec<String>>, Resp> =
        items.iter().take(MAX_SCENES_PER_TILE).map(|item| asset_hrefs(item, names.iter().map(String::as_str))).collect();
    let scenes = match scenes {
        Ok(scenes) => scenes,
        Err(resp) => return resp,
    };

    let engine = ctx.engine;
    let rendered: Result<(Bytes, &'static str), EngineError> = async {
        let formula = pq
            .color_formula
            .as_deref()
            .map(cogzilla_kernel::ColorFormula::parse)
            .transpose()
            .map_err(EngineError::BadRequest)?;
        // Assets that do not lie on one grid cannot be read as the bands of one image.
        let mut first = Vec::with_capacity(scenes[0].len());
        for href in &scenes[0] {
            first.push(engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, pq.nodata))?);
        }
        // A raster with an alpha band is the renderer's too: it reads the alpha as the mask.
        // So is one of two bands, or four and more, asked for plainly: it draws the first,
        // or the first three, where planes would stack them all and TiTiler refuse most.
        let alpha = first.iter().any(|cog| !cog.index.full_res().extra_samples.is_empty())
            || (first.len() == 1 && !matches!(first[0].index.full_res().samples_per_pixel, 1 | 3));
        // Those the renderer draws; in Web Mercator, only where no posted shape cuts the box.
        if mercator && alpha && !planes_needed && mask.is_some() {
            return Err(EngineError::BadRequest(
                "dst_crs 'epsg:3857' is not supported for a posted shape over a raster with an alpha band, or of two bands or more than three asked for whole".into(),
            ));
        }
        if arbitrary_crs && !cogzilla_tiler::mosaic::engine::on_one_grid(&first) {
            return Err(EngineError::BadRequest(format!(
                "multi-asset scenes on different grids are not supported with dst_crs 'epsg:{drawn_epsg}'"
            )));
        }
        let renderer_in_mercator = mercator && mask.is_none() && !planes_needed && (pq.algorithm.is_some() || !planes_can || alpha);
        if !arbitrary_crs && ((mercator && !renderer_in_mercator) || planes_needed || !cogzilla_tiler::mosaic::engine::on_one_grid(&first) || (planes_preferred && !alpha)) {
            if pq.algorithm.is_some() {
                return Err(EngineError::BadRequest(
                    "`algorithm` is not supported with these assets and options yet".into(),
                ));
            }
            // The first item sets the size, by the finest of its rasters: rio-tiler reads
            // each asset at its own and brings them all to the largest.
            let mut res = f64::INFINITY;
            for cog in &first {
                let crs = engine.get_or_build_crs(cog)?;
                let own = warped_resolution(&crs, cog, mercator);
                res = res.min(own.ok_or_else(|| EngineError::BadRequest("cannot place the first item in WGS84".into()))?);
            }
            let (w, h) = part_dims(size, bbox, res);
            if w > u64::from(MAX_PART_SIDE) || h > u64::from(MAX_PART_SIDE) {
                return Err(EngineError::BadRequest(format!(
                    "the image would be {w}x{h} pixels; the limit is {MAX_PART_SIDE} per side (pass max_size, or width and height)"
                )));
            }
            let job = PlanesTile {
                assets: query.assets.clone(),
                as_band: query.asset_as_band,
                expression: expression.clone(),
                selection: query.selection.unwrap_or(Selection::First),
                quality_expr: query.quality_expr.clone(),
                resampling: query.resampling,
                reproject: query.reproject,
                nodata: pq.nodata,
                array,
                window: Window::Part { bbox, mercator, width: w as u32, height: h as u32, size, mask: mask.map(|m| (Arc::new(m.clone()), tokio::sync::OnceCell::new())), burn_mask: burn_polygon_mask, unscale: pq.unscale },
                pool: true,
                index,
            };
            let numeric_rescale = pq.numeric_rescales()?;
            let look = Look {
                rescale: &numeric_rescale,
                colormap: pq.colormap,
                mapped: pq.colormap_explicit,
                custom: custom.as_ref(),
                formula: formula.as_ref(),
                asked: format.map(|(f, ct)| (f, if explicit.as_deref() == Some("jpg") { "image/jpg" } else { ct })),
                jpeg_quality: pq.jpeg_quality,
                return_mask: pq.return_mask,
            };
            let made = job.picture(&engine.tiler, &scenes, w as usize, h as usize, &look, resolve_planes_kind(&job)).await?;
            return Ok(made);
        }
        let params = CrsMosaicParams {
            scenes: &scenes,
            bbox,
            dst_crs: &drawn_crs,
            dst_epsg: drawn_epsg,
            fixed_dims: None,
            size,
            mask,
            asset_as_band: query.asset_as_band,
            resampling: query.resampling,
            reproject: query.reproject,
            selection: query.selection,
            quality_expr: query.quality_expr.as_deref(),
            nodata: pq.nodata,
            unscale: pq.unscale,
            colormap_explicit: pq.colormap_explicit,
            custom_lut: None,
            color_formula: pq.color_formula.as_deref(),
            has_rescale: !pq.rescale.is_empty(),
            want_array: array,
            tiff,
            has_algorithm: pq.algorithm.is_some(),
            format,
            explicit_jpg: explicit.as_deref() == Some("jpg"),
            jpeg_quality: pq.jpeg_quality,
            return_mask: pq.return_mask,
            geotiff_opts: pq.geotiff_write_options(),
            tiff_raw_values: false,
        };
        let mut pq_bands = pq.clone();
        let cb = CrsMosaicCallbacks {
            build_bands: |cog: &cogzilla_io::OpenedCog, n_cogs: usize| {
                let full = cog.index.full_res();
                let default_bands = if n_cogs > 1 { n_cogs as u16 } else { full.samples_per_pixel };
                if pq_bands.rescale.len() > 1 && pq_bands.rescale.len() != 3 {
                    pq_bands.rescale.truncate(1);
                }
                let bands = build_band_request(&pq_bands, default_bands, full.sample_type)
                    .map_err(|e| cogzilla_tiler::TilerError::BadRequest(e.to_string()))?;
                let has_palette = crate::http::has_embedded_palette(&pq_bands, cog, &bands);
                let whole = crate::http::reads_whole_numbers(pq_bands.unscale, &bands, full.sample_type);
                Ok((bands, has_palette, whole))
            },
            apply_unscale: |bands: &mut BandRequest, cogs: &[Arc<cogzilla_io::OpenedCog>]| {
                apply_unscale_cogs(bands, cogs, None);
            },
            paint_selected: |bands: &BandRequest, sel: &Selected, pixels: usize| {
                Paint::of(bands).map(|p| p.rgba(sel, pixels))
            },
            resolve_raw_st: |raw_reads: &[SampleType]| match query.selection {
                Some(Selection::Count) => SampleType::Uint8,
                Some(s) if s.is_dispersion() => SampleType::Float64,
                _ => crate::http::array_type::ArrayRule::of(&pq)
                    .and_then(|r| r.kind(raw_reads, expression.as_deref()))
                    .unwrap_or(SampleType::Float32),
            },
        };
        render_crs_bbox_mosaic(&engine.tiler, &params, cb)
            .await
            .map_err(EngineError::from)
    }
    .await;
    match rendered {
        Ok(made) => {
            let (body, content_type) = as_geotiff(
                made,
                tiff,
                bbox,
                drawn_epsg,
                pq.return_mask,
                pq.geotiff_write_options(),
            );
            let mut resp = Response::new(crate::http::RespBody::Full(Full::new(body)));
            resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
            resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            // The system drawn in is `dst_crs`, or `coord_crs` without one.
            let spelled = query_value(pairs, "dst_crs").or_else(|| query_value(pairs, "coord_crs"));
            placed_as(resp, bbox, drawn_epsg, spelled)
        }
        Err(e) => engine_error(&e),
    }
}


/// `POST {base}/feature[.{format}]` and `POST {base}/feature/{width}x{height}.{format}`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn feature_image(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    hash: &str,
    rest: &[&str],
    body: Option<&Bytes>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let (size, ext) = match rest {
        ["feature"] => (part_size_from_query(pairs), None),
        [one] => (part_size_from_query(pairs), one.strip_prefix("feature.")),
        ["feature", dims] => match path_size(dims, pairs) {
            Ok((size, ext)) => (Ok(size), ext),
            Err(resp) => return resp,
        },
        _ => return detail(StatusCode::NOT_FOUND, "Not Found"),
    };
    let size = match size {
        Ok(s) => s,
        Err(r) => return r,
    };
    let not_a_feature = || invalid_param("body", "body", "Input should be a valid GeoJSON Feature");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
        return not_a_feature();
    };
    // As in TiTiler the body is a Feature; a bare geometry is not taken.
    if geojson.get("type").and_then(Value::as_str) != Some("Feature") || !geojson["geometry"].is_object() {
        return not_a_feature();
    }
    let (mask, bbox) = match PolygonMask::from_geojson(&polygons_of_collection(&geojson)) {
        Ok(m) => m,
        Err(e) => return engine_error(&e.into()),
    };
    // As in titiler-pgstac, the items are those of the feature's bounding box.
    part_image(ctx, pg, hash, &bbox_polygon(bbox), bbox, Some(&mask), size, ext, pq, pairs).await
}

