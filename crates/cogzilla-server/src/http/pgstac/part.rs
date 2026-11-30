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
        if arbitrary_crs && !cogzilla_tiler::mosaic::on_one_grid(&first) {
            return Err(EngineError::BadRequest(format!(
                "multi-asset scenes on different grids are not supported with dst_crs 'epsg:{drawn_epsg}'"
            )));
        }
        let renderer_in_mercator = mercator && mask.is_none() && !planes_needed && (pq.algorithm.is_some() || !planes_can || alpha);
        if !arbitrary_crs && ((mercator && !renderer_in_mercator) || planes_needed || !cogzilla_tiler::mosaic::on_one_grid(&first) || (planes_preferred && !alpha)) {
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
                window: Window::Part { bbox, mercator, width: w as u32, height: h as u32, size, mask: mask.map(|m| (Arc::new(m.clone()), tokio::sync::OnceCell::new())), unscale: pq.unscale },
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
            let made = job.picture(engine, &scenes, w as usize, h as usize, &look).await?;
            return Ok(made);
        }
        let mut canvas: Vec<u8> = Vec::new();
        let (mut width, mut height) = (0usize, 0usize);
        // With a pixel selection other than `first`, or raw `.npy` under `algorithm`: every scene's values,
        // optional painter (not needed for raw `.npy`), and expected band count.
        let mut selecting: Option<(Fold, Option<Paint>, usize)> = None;
        let visual_array = pq.colormap_explicit || formula.is_some() || !pq.rescale.is_empty();
        // Degrees, Web Mercator metres, or arbitrary projected CRS (`dst_crs`).
        let drawn_in = drawn_crs.clone();
        // One band under a colour map, with a colour formula: drawn grey, coloured at the end.
        let mut map_after: Option<MapAfterFormula> = None;
        let mut one_grey = false;
        for (n, scene) in scenes.iter().enumerate() {
            let mut cogs = Vec::with_capacity(scene.len());
            for href in scene {
                cogs.push(engine.store.open_uri(href).await.map(|c| engine.store.with_nodata(&c, pq.nodata))?);
            }
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let full = cogs[0].index.full_res();
            if query.asset_as_band && full.samples_per_pixel > 1 {
                return Err(EngineError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
            }
            if n == 0 {
                // The first item sets the size; the others are drawn onto its grid.
                let res = warped_resolution_crs(&crs, &cogs[0], &drawn_in).ok_or_else(|| {
                    EngineError::BadRequest("cannot place the first item in the requested CRS".into())
                })?;
                let (w, h) = part_dims(size, bbox, res);
                if w > u64::from(MAX_PART_SIDE) || h > u64::from(MAX_PART_SIDE) {
                    return Err(EngineError::BadRequest(format!(
                        "the image would be {w}x{h} pixels; the limit is {MAX_PART_SIDE} per side (pass max_size, or width and height)"
                    )));
                }
                (width, height) = (w as usize, h as usize);
                canvas = vec![0u8; width * height * 4];
            }
            let default_bands =
                if cogs.len() > 1 { cogs.len() as u16 } else { full.samples_per_pixel };
            // The renderer's bands are one or three: ranges that are not one each are the
            // first for all, as TiTiler has it (the shared routes refuse two for one band).
            if pq.rescale.len() > 1 && pq.rescale.len() != 3 {
                pq.rescale.truncate(1);
            }
            let mut bands = build_band_request(&pq, default_bands, full.sample_type)?;
            // Every scene is drawn the same way, and the first says how the picture is finished.
            let taken = match &formula {
                Some(formula) if pq.colormap_explicit => MapAfterFormula::take(formula, &mut bands),
                _ => None,
            };
            if n == 0 {
                map_after = taken;
                one_grey = !pq.colormap_explicit
                    && (one_grey_band(&bands) || query.selection == Some(Selection::Count))
                    && !crate::http::has_embedded_palette(&pq, &cogs[0], &bands);
            }
            // A formula on one band works on the band's byte, which is made here from the
            // values: the first there is, as a mosaic is.
            let exact = formula.is_some() && one_grey_band(&bands) && (map_after.is_some() || one_grey);
            // As on tiles: `resampling` for a source already in the output's projection,
            // `reproject` for one that has to be warped into it.
            let gk = &cogs[0].index.geo_keys;
            let same_projection = match drawn_epsg {
                4326 => matches!(crs, CrsModel::Geographic),
                3857 => matches!(crs, CrsModel::Epsg3857),
                epsg => gk.projected_cs_type == Some(epsg) || gk.geographic_type == Some(epsg),
            };
            let resample = if same_projection { query.resampling } else { query.reproject };
            let raw_npy = array
                && !visual_array
                && !matches!(bands, BandRequest::Terrain { .. })
                && !matches!(bands, BandRequest::Dem { algorithm, .. } if algorithm.is_colorized_rgba());
            if let Some(method) = query.selection.or((exact || raw_npy).then_some(Selection::First)) {
                // The scene's values rather than its colours; only `first` stops early.
                let count = cogzilla_tiler::mosaic::value_bands(&bands);
                if n == 0 {
                    let paint = if raw_npy {
                        None
                    } else {
                        Some(Paint::of(&bands).ok_or_else(|| {
                            EngineError::BadRequest("pixel_selection other than 'first' cannot be used with a terrain encoding".into())
                        })?)
                    };
                    let integer = crate::http::reads_whole_numbers(pq.unscale, &bands, full.sample_type);
                    selecting = Some((
                        fold_within_limits(
                            method,
                            query.quality_expr.as_deref(),
                            scenes.len(),
                            count,
                            width * height,
                            integer,
                            false,
                        )?,
                        paint,
                        count,
                    ));
                }
                let values = render_crs_bbox(&engine.tiler,
                    &cogs,
                    bbox,
                    &drawn_in,
                    width as u32,
                    height as u32,
                    mask,
                    &bands,
                    resample,
                    OutputFormat::RawF32,
                    None,
                    None,
                    None,
                    true,
                    pq.unscale,
                )
                .await?;
                if let Some((fold, _, _)) = &mut selecting
                    && values.len() == count * width * height * 4
                {
                    fold.add_le_bytes(&values);
                    if fold.is_done() {
                        break;
                    }
                }
                continue;
            }
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let rgba = render_crs_bbox(&engine.tiler,
                &cogs,
                bbox,
                &drawn_in,
                width as u32,
                height as u32,
                mask,
                &bands,
                resample,
                OutputFormat::RawRgba,
                None,
                None,
                None,
                true,
                pq.unscale,
            )
            .await?;
            if rgba.len() != canvas.len() {
                return Err(EngineError::BadRequest("unexpected image size from the renderer".into()));
            }
            let mut empty = 0usize;
            for (dst, src) in canvas.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
                if dst[3] == 0 {
                    if src[3] != 0 {
                        dst.copy_from_slice(src);
                    } else {
                        empty += 1;
                    }
                }
            }
            if empty == 0 {
                break;
            }
        }
        if let Some((fold, paint, count)) = selecting {
            if let Some(selected) = fold.finish() {
                if array && !visual_array {
                    let raw_reads: Vec<SampleType> =
                        first.iter().map(|c| c.index.full_res().sample_type).collect();
                    let raw_st = match query.selection {
                        Some(Selection::Count) => SampleType::Uint8,
                        Some(s) if s.is_dispersion() => SampleType::Float64,
                        _ => crate::http::array_type::ArrayRule::of(&pq)
                            .and_then(|r| r.kind(&raw_reads, expression.as_deref()))
                            .unwrap_or(SampleType::Float32),
                    };
                    let npy = npy_array(
                        &selected.values,
                        selected.bands,
                        width,
                        height,
                        raw_st,
                        pq.return_mask,
                        None,
                    );
                    return Ok((npy, "application/x-binary"));
                }
                if let Some(paint) = paint {
                    canvas = paint.rgba(&selected, width * height);
                }
            } else if array && !visual_array {
                let empty = vec![f32::NAN; count.saturating_mul(width).saturating_mul(height)];
                return Ok((
                    npy_array(&empty, count, width, height, SampleType::Float32, pq.return_mask, None),
                    "application/x-binary",
                ));
            }
        }
        match (&map_after, formula) {
            (Some(map_after), _) => map_after.colour(&mut canvas),
            (None, Some(formula)) => {
                // One band is the formula's red, and the picture is of that band alone.
                let grey = one_grey && canvas.chunks_exact(4).all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
                formula.apply_buffer_in_place(&mut canvas, 4);
                if grey {
                    canvas.chunks_exact_mut(4).for_each(|p| (p[1], p[2]) = (p[0], p[0]));
                }
            }
            (None, None) => {}
        }
        // One band, or a count, is a grey picture as on tiles: one channel, or two with the mask.
        let grey = one_grey && canvas.chunks_exact(4).all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
        if array {
            return Ok((rgba_to_npy_u8(&canvas, width, height, grey, pq.return_mask), "application/x-binary"));
        }
        let (format, content_type) = match format {
            Some((f, ct)) => (f, if explicit.as_deref() == Some("jpg") { "image/jpg" } else { ct }),
            None => {
                let opaque = canvas.chunks_exact(4).all(|p| p[3] == 255);
                parse_ext_format(if opaque { "jpg" } else { "png" }, None, pq.jpeg_quality)?
            }
        };
        let made = if grey {
            encode_picture(canvas, width, height, None, Some((format, content_type)), pq.jpeg_quality, pq.return_mask, true)?
        } else {
            (encode_rgba_output_colour(width, height, &canvas, format, pq.return_mask), content_type)
        };
        // The renderer's picture under `algorithm`, asked for as a GeoTIFF: its RGBA, placed.
        if made.1 == crate::http::GEOTIFF_CONTENT_TYPE && made.0.len() == width * height * 4 {
            let body = cogzilla_kernel::geotiff::encode_geotiff_rgba_with_options(
                width as u32,
                height as u32,
                &made.0,
                bbox,
                drawn_epsg,
                pq.return_mask,
                pq.geotiff_write_options(),
            );
            return Ok((body, made.1));
        }
        Ok(made)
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


/// A feature whose geometry is a GeometryCollection of polygons alone, as the one
/// MultiPolygon the mask reads: GDAL burns every member, which is their union. Read this
/// way a collection is bounded by the mask's limits on rings and vertices, as any shape is,
/// and not by its limits on members (64) and nesting (8), which titiler-pgstac has not got.
/// Any other feature, a collection with a line or a point in it among them, is returned
/// as it is for the mask's own parser.
pub(super) fn polygons_of_collection(feature: &Value) -> std::borrow::Cow<'_, Value> {
    fn gather<'a>(geometry: &'a Value, into: &mut Vec<&'a Value>, depth: usize) -> bool {
        match geometry.get("type").and_then(Value::as_str) {
            Some("Polygon") => {
                into.push(&geometry["coordinates"]);
                true
            }
            Some("MultiPolygon") => geometry["coordinates"].as_array().is_some_and(|polygons| {
                into.extend(polygons);
                true
            }),
            Some("GeometryCollection") if depth < 16 => geometry["geometries"]
                .as_array()
                .is_some_and(|members| members.iter().all(|member| gather(member, into, depth + 1))),
            _ => false,
        }
    }
    let geometry = &feature["geometry"];
    let mut polygons = Vec::new();
    if geometry.get("type").and_then(Value::as_str) == Some("GeometryCollection")
        && gather(geometry, &mut polygons, 0)
        && !polygons.is_empty()
    {
        return std::borrow::Cow::Owned(json!({ "type": "MultiPolygon", "coordinates": polygons }));
    }
    std::borrow::Cow::Borrowed(feature)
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

