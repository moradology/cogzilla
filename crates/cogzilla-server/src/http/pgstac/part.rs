
use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_pgstac::PgStac;
use cogzilla_pgstac::query_params::{own_size_error, query_value};
use cogzilla_pgstac::search_meta::bbox_polygon;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::pgstac_ops::{CrsMosaicCallbacks, CrsMosaicParams, Look, MosaicColormap, PartSize, PlanesTile, Window, as_geotiff, burn_polygon_mask, compute_part_planes_dims, open_first_scene_cogs, polygons_of_collection, render_crs_bbox_mosaic, resolve_part_bboxes};
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_type::ArrayRule;
use crate::http::band_request::{apply_unscale_cogs, build_render_style};
use crate::http::paint::Paint;
use crate::http::parsing::parse_ext_format;
use crate::http::pgstac::{Ctx, MAX_SCENES_PER_TILE, db_error, detail, engine_error, invalid_param, no_content, pixel_items, placed_as, resolve_planes_kind};
use crate::http::pgstac::search::asset_hrefs;
use crate::http::pgstac::validation::{check_mosaic_query, expression_names, format_error, normalized_index_as_band_math, part_grid, part_size_from_query, path_size, planes_read_all, renderer_assets, wants_planes};
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use http_body_util::Full;
use hyper::{Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use serde_json::Value;
use std::sync::Arc;
pub(super) async fn run_crs_mosaic(
    engine: &TileEngine, params: &CrsMosaicParams<'_>, pq: &ParsedQuery,
    selection: Option<Selection>, expr_override: Option<&str>,
) -> Result<(Bytes, &'static str), EngineError> {
    let mut pq_bands = pq.clone();
    let cb = CrsMosaicCallbacks {
        build_bands: |cog: &cogzilla_io::OpenedCog, n_cogs: usize| {
            let full = cog.index.full_res();
            let default_bands = if n_cogs > 1 { n_cogs as u16 } else { full.samples_per_pixel };
            if pq_bands.rescale.len() > 1 && pq_bands.rescale.len() != 3 { pq_bands.rescale.truncate(1); }
            let style = build_render_style(&pq_bands, default_bands, full.sample_type)?;
            let bands = crate::http::band_request::build_band_request_from_style(&style)?;
            Ok((bands, crate::http::request_helpers::has_embedded_palette(&pq_bands, cog, &style), crate::http::parsing::reads_whole_numbers(pq_bands.unscale, &style, full.sample_type)))
        },
        apply_unscale: |bands: &mut BandRequest, cogs: &[Arc<cogzilla_io::OpenedCog>]| {
            let mut style = RenderStyle::from(&*bands);
            apply_unscale_cogs(&mut style, cogs, None);
            if let Ok(b) = crate::http::band_request::build_band_request_from_style(&style) {
                *bands = b;
            }
        },
        paint_selected: |bands: &BandRequest, sel: &Selected, pixels: usize| Paint::of(&RenderStyle::from(bands)).map(|p| p.rgba(sel, pixels)),
        resolve_raw_st: |raw_reads: &[SampleType]| match selection {
            Some(Selection::Count) => SampleType::Uint8,
            Some(s) if s.is_dispersion() => SampleType::Float64,
            _ => ArrayRule::of(pq).and_then(|r| r.kind(raw_reads, expr_override)).unwrap_or(SampleType::Float32),
        },
    };
    render_crs_bbox_mosaic(&engine.tiler, params, cb).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn part_image(
    ctx: &Ctx<'_>, pg: &PgStac, hash: &str, geometry: &Value, bbox: [f64; 4],
    mask: Option<&PolygonMask>, size: PartSize, ext: Option<&str>, pq: ParsedQuery, pairs: &[(String, String)],
) -> Resp {
    part_image_of(ctx, pg, hash, geometry, None, bbox, mask, size, ext, pq, pairs).await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn part_image_of(
    ctx: &Ctx<'_>, pg: &PgStac, hash: &str, geometry: &Value, searched: Option<&Value>,
    bbox: [f64; 4], mask: Option<&PolygonMask>, size: PartSize, ext: Option<&str>,
    mut pq: ParsedQuery, pairs: &[(String, String)],
) -> Resp {
    let res: Result<Resp, Resp> = async {
        if let Some(resp) = format_error(ext) { return Err(resp); }
        let index = normalized_index_as_band_math(&mut pq, ext);
        let tiff = matches!(ext.or(pq.format_param.as_deref()), Some("tif" | "tiff")) && pq.algorithm.is_none();
        let ext = if tiff { Some("npy") } else { ext };
        pq.errors.retain(|e| !own_size_error(e));
        let query = check_mosaic_query(&pq, pairs)?;
        let nearest = query.resampling == ResampleMode::Nearest && query.reproject == ResampleMode::Nearest;
        let planes_can = planes_read_all(&pq, &query);
        let custom = pq.custom_colormap_json.as_deref().map(MosaicColormap::parse).transpose().map_err(|e| detail(StatusCode::BAD_REQUEST, e))?.flatten();
        let array = matches!(ext.or(pq.format_param.as_deref()), Some("npy"));
        let planes_needed = wants_planes(&pq, &query) || custom.is_some() || pq.nodata.is_some() || (array && pq.algorithm.is_none());
        let planes_preferred = nearest && pq.algorithm.is_none() && planes_can;

        let (given_crs, given_epsg) = if pq.coord_crs_3857 {
            (CrsModel::Epsg3857, 3857u16)
        } else if let (Some(crs), Some(epsg)) = (pq.coord_crs.clone(), pq.coord_crs_epsg) {
            (crs, epsg)
        } else if let Some(raw) = query_value(pairs, "coord_crs") {
            crate::http::parse_coord_crs_with_epsg(raw).map_err(|_| detail(StatusCode::BAD_REQUEST, format!("coord_crs '{}' is not supported on pgSTAC mosaic routes", raw.to_ascii_lowercase())))?
        } else {
            (CrsModel::Geographic, 4326u16)
        };
        let (drawn_crs, drawn_epsg) = match query_value(pairs, "dst_crs") {
            None => (given_crs.clone(), given_epsg),
            Some(dst) => crate::http::parse_coord_crs_with_epsg(dst).map_err(|_| detail(StatusCode::BAD_REQUEST, format!("dst_crs '{dst}' is not supported on pgSTAC mosaic routes")))?,
        };
        let (mercator, arbitrary_crs) = (drawn_epsg == 3857, drawn_epsg != 4326 && drawn_epsg != 3857);
        if arbitrary_crs && custom.is_some() {
            return Err(detail(StatusCode::BAD_REQUEST, format!("custom JSON colormap is not supported with dst_crs 'epsg:{drawn_epsg}' on pgSTAC mosaic routes")));
        }
        let expression = pq.expr_raw.clone();
        let names = if planes_needed && !arbitrary_crs { expression_names(&pq, &query)? } else { renderer_assets(&mut pq, &query)? };
        if given_epsg != 4326 && mask.is_some() {
            return Err(detail(StatusCode::BAD_REQUEST, format!("coord_crs 'epsg:{given_epsg}' is not supported for a posted shape (use epsg:4326)")));
        }
        let Some((in_degrees, bbox)) = resolve_part_bboxes(
            bbox, given_epsg, &given_crs, drawn_epsg, &drawn_crs, mask.is_some(),
            |b, c| crate::http::geo::bbox_to_wgs84(b, Some(c)).map_err(|e| e.to_string()),
            |b, c| crate::http::geo::reproject_wgs84_bounds(b, c).map_err(|e| e.to_string()),
        ).map_err(|msg| detail(StatusCode::BAD_REQUEST, msg))? else { return Ok(no_content()); };
        let own_geometry = (given_epsg != 4326).then(|| bbox_polygon(in_degrees));
        let geometry = searched.or(own_geometry.as_ref()).unwrap_or(geometry);
        if mercator && mask.is_some() && !(planes_can && pq.algorithm.is_none()) {
            return Err(detail(StatusCode::BAD_REQUEST, "dst_crs 'epsg:3857' is not drawn for a posted shape with `algorithm`, or with band math only the renderer reads"));
        }
        let explicit = ext.map(str::to_string).or_else(|| pq.format_param.clone());
        let format = explicit.as_deref().map(|e| parse_ext_format(e, pq.webp_quality, pq.jpeg_quality)).transpose().map_err(|e| engine_error(&e))?;
        if matches!(format, Some((OutputFormat::RawF32, _))) {
            return Err(detail(StatusCode::BAD_REQUEST, "bare arrays are not written on pgSTAC bbox and feature routes; ask for `.npy`"));
        }
        let whole_box = matches!(format, Some((OutputFormat::Jpeg { .. }, _))) && pq.rescale.is_empty();
        let mask = (!whole_box).then_some(mask).flatten();
        let grid = if mercator || arbitrary_crs || pq.nodata.is_some() { None } else { part_grid(size, bbox) };
        let items = pixel_items(ctx, pg, geometry, hash, query.limits, &names, grid, query.lookup).await.map_err(|e| db_error(&e))?;
        if items.is_empty() { return Ok(no_content()); }
        let scenes: Vec<Vec<String>> = items.iter().take(MAX_SCENES_PER_TILE)
            .map(|item| asset_hrefs(item, names.iter().map(String::as_str))).collect::<Result<_, _>>()?;

        let engine = ctx.engine;
        let made: (Bytes, &'static str) = async {
            let formula = pq.color_formula.as_deref().map(cogzilla_kernel::ColorFormula::parse).transpose().map_err(EngineError::BadRequest)?;
            let (first, alpha) = open_first_scene_cogs(&engine.tiler, &scenes[0], pq.nodata.map(|v| v as f32)).await?;
            if mercator && alpha && !planes_needed && mask.is_some() {
                return Err(EngineError::BadRequest("dst_crs 'epsg:3857' is not supported for a posted shape over a raster with an alpha band, or of two bands or more than three asked for whole".into()));
            }
            if arbitrary_crs && !cogzilla_tiler::mosaic::engine::on_one_grid(&first) {
                return Err(EngineError::BadRequest(format!("multi-asset scenes on different grids are not supported with dst_crs 'epsg:{drawn_epsg}'")));
            }
            let renderer_in_mercator = mercator && mask.is_none() && !planes_needed && (pq.algorithm.is_some() || !planes_can || alpha);
            if !arbitrary_crs && ((mercator && !renderer_in_mercator) || planes_needed || !cogzilla_tiler::mosaic::engine::on_one_grid(&first) || (planes_preferred && !alpha)) {
                if pq.algorithm.is_some() { return Err(EngineError::BadRequest("`algorithm` is not supported with these assets and options yet".into())); }
                let (w, h) = compute_part_planes_dims(&engine.tiler, &first, mercator, size, bbox)?;
                let job = PlanesTile {
                    assets: query.assets.clone(), as_band: query.asset_as_band, expression: expression.clone(),
                    selection: query.selection.unwrap_or(Selection::First), quality_expr: query.quality_expr.clone(),
                    resampling: query.resampling, reproject: query.reproject, nodata: pq.nodata.map(|v| v as f32), array,
                    window: Window::Part {
                        bbox, mercator, width: w as u32, height: h as u32, size,
                        mask: mask.map(|m| (Arc::new(m.clone()), tokio::sync::OnceCell::new())),
                        burn_mask: burn_polygon_mask, unscale: pq.unscale,
                    },
                    pool: true, index,
                };
                let numeric_rescale = pq.numeric_rescales()?;
                let look = Look {
                    rescale: &numeric_rescale, colormap: pq.colormap, mapped: pq.colormap_explicit,
                    custom: custom.as_ref(), formula: formula.as_ref(),
                    asked: format.map(|(f, ct)| (f, if explicit.as_deref() == Some("jpg") { "image/jpg" } else { ct })),
                    jpeg_quality: pq.jpeg_quality, return_mask: pq.return_mask,
                };
                return job.picture(&engine.tiler, &scenes, w as usize, h as usize, &look, resolve_planes_kind(&job)).await;
            }
            let params = CrsMosaicParams {
                scenes: &scenes, bbox, dst_crs: &drawn_crs, dst_epsg: drawn_epsg, fixed_dims: None, size, mask,
                asset_as_band: query.asset_as_band, resampling: query.resampling, reproject: query.reproject,
                selection: query.selection, quality_expr: query.quality_expr.as_deref(), nodata: pq.nodata.map(|v| v as f32),
                unscale: pq.unscale, colormap_explicit: pq.colormap_explicit, custom_lut: None,
                color_formula: pq.color_formula.as_deref(), has_rescale: !pq.rescale.is_empty(),
                want_array: array, tiff, has_algorithm: pq.algorithm.is_some(), format,
                explicit_jpg: explicit.as_deref() == Some("jpg"), jpeg_quality: pq.jpeg_quality,
                return_mask: pq.return_mask, geotiff_opts: pq.geotiff_write_options(), tiff_raw_values: false,
            };
            run_crs_mosaic(engine, &params, &pq, query.selection, expression.as_deref()).await
        }.await.map_err(|e| engine_error(&e))?;

        let (body, content_type) = as_geotiff(made, tiff, bbox, drawn_epsg, pq.return_mask, pq.geotiff_write_options());
        let mut resp = Response::new(crate::http::RespBody::Full(Full::new(body)));
        resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        Ok(placed_as(resp, bbox, drawn_epsg, query_value(pairs, "dst_crs").or_else(|| query_value(pairs, "coord_crs"))))
    }.await;
    match res { Ok(r) | Err(r) => r }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn feature_image(
    ctx: &Ctx<'_>, pg: &PgStac, hash: &str, rest: &[&str],
    body: Option<&Bytes>, pq: ParsedQuery, pairs: &[(String, String)],
) -> Resp {
    let (size, ext) = match rest {
        ["feature"] => (part_size_from_query(pairs), None),
        [one] => (part_size_from_query(pairs), one.strip_prefix("feature.")),
        ["feature", dims] => match path_size(dims, pairs) { Ok((s, e)) => (Ok(s), e), Err(r) => return r },
        _ => return detail(StatusCode::NOT_FOUND, "Not Found"),
    };
    let size = match size { Ok(s) => s, Err(r) => return r };
    let not_a_feature = || invalid_param("body", "body", "Input should be a valid GeoJSON Feature");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else { return not_a_feature(); };
    if geojson.get("type").and_then(Value::as_str) != Some("Feature") || !geojson["geometry"].is_object() { return not_a_feature(); }
    let (mask, bbox) = match PolygonMask::from_geojson(&polygons_of_collection(&geojson)) { Ok(m) => m, Err(e) => return engine_error(&e.into()) };
    part_image(ctx, pg, hash, &bbox_polygon(bbox), bbox, Some(&mask), size, ext, pq, pairs).await
}
