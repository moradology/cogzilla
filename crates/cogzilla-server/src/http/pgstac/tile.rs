use super::*;

/// Render a mosaic tile in a non-WebMercator TileMatrixSet (geographic TMSs delegate to
/// `part_image_of`; projected TMSs composite scenes via `render_crs_bbox`).
#[allow(clippy::too_many_arguments)]
pub(super) async fn render_non_mercator_tms_tile(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    id: &str,
    tms_def: &'static cogzilla_tms::TmsDef,
    addr: TmsTileAddr,
    scale: Option<u32>,
    ext: &str,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    if scale.is_some_and(|s| !(1..=8).contains(&s)) {
        return detail(StatusCode::BAD_REQUEST, "a tile's scale is from @1x to @8x");
    }
    if (pq.buffer * 2.0).fract() != 0.0 {
        return detail(StatusCode::BAD_REQUEST, "`buffer` must be a multiple of `0.5`");
    }
    let side = scale.map_or(pq.tile_size, |s| s * 256);
    let grown = (side as f32 + 2.0 * pq.buffer).round() as u32;
    let Some(bbox) = tms_def.tile_bounds_for_matrix(addr.matrix, addr.x, addr.y, pq.buffer, side) else {
        return no_content();
    };
    let Some(under) = tms_tile_polygon(tms_def, addr) else {
        return no_content();
    };
    if tms_def.epsg == 4326 {
        pq.buffer = 0.0;
        pq.coord_crs_3857 = false;
        pq.coord_crs = None;
        pq.coord_crs_epsg = None;
        const OF_A_BOX: [&str; 6] = ["buffer", "coord_crs", "dst_crs", "width", "height", "max_size"];
        let filtered: Vec<(String, String)> = pairs
            .iter()
            .filter(|(k, _)| !OF_A_BOX.contains(&k.as_str()))
            .cloned()
            .collect();
        let ext_opt = (!ext.is_empty()).then_some(ext);
        let resp = Box::pin(part_image_of(
            ctx,
            pg,
            id,
            &under,
            Some(&under),
            bbox,
            None,
            PartSize::Exact(grown, grown),
            ext_opt,
            pq,
            &filtered,
        ))
        .await;
        let spelled = if tms_def.id == "WorldCRS84Quad" { Some("crs84") } else { Some("epsg:4326") };
        return placed_as(resp, bbox, 4326, spelled);
    }

    let dst_crs = match tms_def.crs_model() {
        Ok(c) => c,
        Err(e) => return engine_error(&e.into()),
    };
    let ext_opt = (!ext.is_empty()).then_some(ext);
    let _index = normalized_index_as_band_math(&mut pq, ext_opt);
    let query = match check_mosaic_query(&pq, pairs) {
        Ok(q) => q,
        Err(r) => return r,
    };
    let custom_lut = match pq
        .custom_colormap_json
        .as_deref()
        .map(|j| {
            cogzilla_kernel::CustomColormap::from_json_str_with_type(
                j,
                !pq.rescale.is_empty(),
                pq.colormap_type_linear,
            )
        })
        .transpose()
    {
        Ok(m) => m,
        Err(e) => return detail(StatusCode::BAD_REQUEST, e),
    };
    let names = match renderer_assets(&mut pq, &query) {
        Ok(n) => n,
        Err(r) => return r,
    };
    let explicit = ext_opt.map(str::to_string).or_else(|| pq.format_param.clone());
    let tiff = matches!(explicit.as_deref(), Some("tif" | "tiff"));
    let format = match explicit.as_deref() {
        None => None,
        Some(e) => match parse_ext_format(e, pq.webp_quality, pq.jpeg_quality) {
            Ok(f) => Some(f),
            Err(e) => return engine_error(&e.into()),
        },
    };
    if matches!(format, Some((OutputFormat::RawF32, _))) {
        return detail(
            StatusCode::BAD_REQUEST,
            "bare arrays are not written on non-WebMercator pgSTAC tiles; ask for `.npy` or `.tif`",
        );
    }
    let items = match pixel_items(ctx, pg, &under, id, query.limits, &names, None, query.lookup).await {
        Ok(items) => items,
        Err(e) => return db_error(&e),
    };
    if items.is_empty() {
        return no_content();
    }
    let scenes: Result<Vec<Vec<String>>, Resp> = items
        .iter()
        .take(MAX_SCENES_PER_TILE)
        .map(|item| asset_hrefs(item, names.iter().map(String::as_str)))
        .collect();
    let scenes = match scenes {
        Ok(s) => s,
        Err(r) => return r,
    };

    let dim = grown as usize;
    let engine = ctx.engine;
    let want_array = matches!(format, Some((OutputFormat::Npy, _)));
    let params = CrsMosaicParams {
        scenes: &scenes,
        bbox,
        dst_crs: &dst_crs,
        dst_epsg: tms_def.epsg,
        fixed_dims: Some((dim, dim)),
        size: PartSize::Exact(grown, grown),
        mask: None,
        asset_as_band: query.asset_as_band,
        resampling: query.resampling,
        reproject: query.reproject,
        selection: query.selection,
        quality_expr: query.quality_expr.as_deref(),
        nodata: pq.nodata,
        unscale: pq.unscale,
        colormap_explicit: pq.colormap_explicit,
        custom_lut: custom_lut.as_ref(),
        color_formula: pq.color_formula.as_deref(),
        has_rescale: !pq.rescale.is_empty(),
        want_array,
        tiff,
        has_algorithm: pq.algorithm.is_some(),
        format,
        explicit_jpg: explicit.as_deref() == Some("jpg"),
        jpeg_quality: pq.jpeg_quality,
        return_mask: pq.return_mask,
        geotiff_opts: pq.geotiff_write_options(),
        tiff_raw_values: true,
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
            _ => ArrayRule::of(&pq)
                .and_then(|r| r.kind(raw_reads, pq.expr_raw.as_deref()))
                .unwrap_or(SampleType::Float32),
        },
    };
    let rendered = render_crs_bbox_mosaic(&engine.tiler, &params, cb)
        .await
        .map_err(EngineError::from);
    match rendered {
        Ok(made) => placed(crate::http::to_http_response(engine, Ok(made), ctx.if_none_match), bbox, tms_def.epsg),
        Err(e) => engine_error(&e),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn tile(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    id: &str,
    tile: TileCoord,
    scale: Option<u32>,
    ext: &str,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    // A tile with a `buffer` is the tile's box grown by that many pixels on every side,
    // at a size grown as much: to rio-tiler, and here, a box in Web Mercator like any other.
    // The renderer draws tiles of 256 and 512 pixels, and planes no algorithm: a tile of
    // another size under `algorithm`, or with band math only the renderer reads, is drawn
    // as its box too, with no buffer.
    let odd_for_renderer = !matches!(scale.map_or(pq.tile_size, |s| s * 256), 256 | 512)
        && (pq.algorithm.is_some() || check_mosaic_query(&pq, pairs).is_ok_and(|q| !planes_read_all(&pq, &q)));
    if pq.buffer > 0.0 || odd_for_renderer {
        let buffer_asked = pq.buffer;
        if scale.is_some_and(|s| !(1..=8).contains(&s)) {
            return detail(StatusCode::BAD_REQUEST, "a tile's scale is from @1x to @8x");
        }
        pq.buffer = 0.0;
        // A box has no bare array: said here, in a tile's words, sooner than further on in a box's.
        let raw = matches!(ext, "bin" | "raw" | "f32") || matches!(query_value(pairs, "format"), Some("bin" | "raw" | "f32"));
        if let Err(r) = check_mosaic_query(&pq, pairs) {
            return r;
        }
        if raw {
            return detail(
                StatusCode::BAD_REQUEST,
                "a tile with a `buffer`, or of a size other than 256 and 512 drawn by the renderer, is drawn as a picture, `.npy` or `.tif`",
            );
        }
        let buffer = buffer_asked;
        // As in rio-tiler, which grows the tile by whole pixels: halves, since both sides grow.
        if (buffer * 2.0).fract() != 0.0 {
            return detail(StatusCode::BAD_REQUEST, "`buffer` must be a multiple of `0.5`");
        }
        let side = scale.map_or(pq.tile_size, |s| s * 256);
        let grown = (side as f32 + 2.0 * buffer).round() as u32;
        let bbox = crate::http::web_mercator_buffered_3857_bbox(tile.z, tile.x, tile.y, buffer, side);
        pq.coord_crs_3857 = true;
        // What a box reads and a tile passes over: the system is the tile's, and so is the size.
        const OF_A_BOX: [&str; 6] = ["buffer", "coord_crs", "dst_crs", "width", "height", "max_size"];
        let pairs: Vec<(String, String)> = pairs.iter().filter(|(k, _)| !OF_A_BOX.contains(&k.as_str())).cloned().collect();
        let ext = (!ext.is_empty()).then_some(ext);
        let size = PartSize::Exact(grown, grown);
        let under = tile_polygon(tile);
        return Box::pin(part_image_of(ctx, pg, id, &under, Some(&under), bbox, None, size, ext, pq, &pairs)).await;
    }
    // (A buffered tile is a box, which does this for itself.)
    let index = normalized_index_as_band_math(&mut pq, Some(ext).filter(|e| !e.is_empty()));
    let query = match check_mosaic_query(&pq, pairs) {
        Ok(q) => q,
        Err(r) => return r,
    };
    // What the renderer cannot draw in one pass is made from planes instead. So is a tile
    // with nearest-neighbour resampling, whose planes are read the way GDAL's warp reads
    // and are TiTiler's pixels; the renderer draws the other methods, the algorithms, and
    // band math only its own engine reads.
    // A colour map given as JSON is applied to planes; the renderer on this road has none.
    let custom = match pq.custom_colormap_json.as_deref().map(MosaicColormap::parse).transpose() {
        Ok(map) => map.flatten(),
        Err(e) => return detail(StatusCode::BAD_REQUEST, e),
    };
    // So is a `nodata` of the request's own: the renderer on this road reads the raster's.
    let nodata = pq.nodata;
    let planes_wanted = wants_planes(&pq, &query) || custom.is_some() || nodata.is_some();
    let planes_can = planes_read_all(&pq, &query) && pq.algorithm.is_none();
    let planes_preferred =
        planes_can && query.resampling == ResampleMode::Nearest && query.reproject == ResampleMode::Nearest;
    // The request's own band math, before an asset's is put in its place for the renderer.
    let expression = pq.expr_raw.clone();
    let names = if planes_wanted { expression_names(&pq, &query) } else { renderer_assets(&mut pq, &query) };
    let names = match names {
        Ok(names) => names,
        Err(r) => return r,
    };
    // `@{n}x` is a tile of n times 256 pixels, within the sizes `tilesize` takes.
    if scale.is_some_and(|s| !(1..=8).contains(&s)) {
        return detail(StatusCode::BAD_REQUEST, "a tile's scale is from @1x to @8x");
    }
    // A `nodata` of the request's own leaves the listing to pgSTAC's search: the lean
    // lookup passes over an item whose footprint adds nothing, and its raster may not.
    let grid = if pq.nodata.is_some() { None } else { tile_grid(scale, &pq) };
    let items = match pixel_items(ctx, pg, &tile_polygon(tile), id, query.limits, &names, grid, query.lookup).await {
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

    // An explicit extension, then `format=`, then TiTiler's rule: JPEG when every pixel is
    // valid and PNG when some are not.
    let explicit = if ext.is_empty() {
        pq.format_param.clone().unwrap_or_default()
    } else {
        ext.to_string()
    };
    // A GeoTIFF is the array with a place on the ground: it is made as the array is, and
    // wrapped at the end.
    let tiff = matches!(explicit.as_str(), "tif" | "tiff");
    let explicit = if tiff { "npy".to_string() } else { explicit };
    let auto_format = explicit.is_empty();
    let (resampling, reproject) = (query.resampling, query.reproject);
    let asset_as_band = query.asset_as_band;
    let selection = query.selection;
    let quality_expr = query.quality_expr;
    let return_mask = pq.return_mask;
    let jpeg_quality = pq.jpeg_quality;
    let engine = ctx.engine;
    let specs = query.assets;
    let dim = scale.map_or(pq.tile_size, |s| s.saturating_mul(256));
    let cache_key = format!("{}?{}#{:x}", ctx.path, ctx.raw_query, source_identity(&scenes));
    let rendered = engine
        .tile_cache
        .get_or_render(cache_key, || async {
            let pq_tile = if pq.rescale.len() > 1 && pq.rescale.len() != 3 {
                let mut first = pq.clone();
                first.rescale.truncate(1);
                std::borrow::Cow::Owned(first)
            } else {
                std::borrow::Cow::Borrowed(&pq)
            };
            let pq_ref: &ParsedQuery = &pq_tile;
            let params = WebMercatorTileParams {
                scenes: &scenes,
                specs: &specs,
                tile,
                dim,
                explicit: &explicit,
                tiff,
                auto_format,
                resampling,
                reproject,
                asset_as_band,
                selection,
                quality_expr: quality_expr.as_deref(),
                expression: expression.as_deref(),
                has_algorithm: pq.algorithm.is_some(),
                nodata,
                unscale: pq.unscale,
                return_mask,
                jpeg_quality,
                colormap: pq.colormap,
                colormap_explicit: pq.colormap_explicit,
                custom: custom.as_ref(),
                color_formula: pq.color_formula.as_deref(),
                has_rescale: !pq.rescale.is_empty(),
                planes_wanted,
                planes_can,
                planes_preferred,
                index,
                geotiff_opts: pq.geotiff_write_options(),
            };
            let cb = WebMercatorTileCallbacks {
                parse_format: |e: &str| {
                    parse_ext_format(e, pq.webp_quality, jpeg_quality)
                        .map_err(|err| cogzilla_tiler::TilerError::BadRequest(err.to_string()))
                },
                numeric_rescales: || {
                    pq.numeric_rescales()
                        .map_err(|err| cogzilla_tiler::TilerError::BadRequest(err.to_string()))
                },
                first_numeric_rescale: || {
                    pq_ref
                        .first_numeric_rescale()
                        .map_err(|err| cogzilla_tiler::TilerError::BadRequest(err.to_string()))
                },
                build_tile_request: |default_bands, st, first: &Arc<cogzilla_io::OpenedCog>| {
                    build_tile_request(
                        Some(engine),
                        tile,
                        scale,
                        Some(explicit.as_str()),
                        pq_ref,
                        default_bands,
                        st,
                        false,
                        Some(first),
                    )
                    .map_err(|err| cogzilla_tiler::TilerError::BadRequest(err.to_string()))
                },
                has_embedded_palette: |first: &cogzilla_io::OpenedCog, bands: &BandRequest| {
                    crate::http::has_embedded_palette(pq_ref, first, bands)
                },
                reads_whole_numbers: |bands: &BandRequest, st| {
                    crate::http::reads_whole_numbers(pq_ref.unscale, bands, st)
                },
                paint_selected: |bands: &BandRequest, sel: &Selected, pixels| {
                    Paint::of(bands).map(|p| p.rgba(sel, pixels))
                },
                wrap_geotiff: |made, ct, fmt, d, lies| {
                    crate::http::wrap_geotiff_fmt(made, ct, fmt, d, d, lies, 3857, return_mask, pq.geotiff_write_options())
                },
                resolve_array_kind: |reads: &[SampleType], is_band_math| {
                    let rule = if is_band_math {
                        ArrayRule::Math { unscale: pq_ref.unscale }
                    } else {
                        ArrayRule::Data { unscale: pq_ref.unscale, resampled: false }
                    };
                    rule.kind(reads, is_band_math.then_some(pq_ref.expr_raw.as_deref()).flatten())
                },
                resolve_planes_kind: |job: &PlanesTile, widest, math| resolve_planes_kind(job)(widest, math),
            };
            render_web_mercator_mosaic_tile(&engine.tiler, &params, cb)
                .await
                .map_err(EngineError::from)
        })
        .await;
    match rendered {
        Ok(made) => {
            let (west, south, east, north) = tile_bounds_3857(tile);
            placed(to_http_response_cached(engine, Ok(made), ctx.if_none_match), [west, south, east, north], 3857)
        }
        Err(e) => engine_error(&e),
    }
}

