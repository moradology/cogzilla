use crate::http::Resp;
use crate::http::array_type::ArrayRule;
use crate::http::band_request::to_style_inputs;
use crate::http::parsing::parse_pq_ext_format;
use crate::http::pgstac::search::collect_scenes;
use crate::http::pgstac::validation::{
    check_mosaic_query, expression_names, format_error, normalized_index_as_band_math,
    parse_feature_body, parse_feature_path, part_grid, planes_read_all, renderer_assets,
    resolve_coord_crs, resolve_dst_crs, resolve_pg_part_bboxes, wants_planes,
};
use crate::http::pgstac::{
    Ctx, MosaicSource, PixelItemsQuery, db_error, detail, engine_error, no_content, pixel_items,
    placed_as,
};
use crate::http::query::ParsedQuery;
use crate::pgstac_http::query_params::{own_size_error, query_value};
use crate::pgstac_http::search_meta::bbox_polygon;
use crate::stats::PolygonMask;
use bytes::Bytes;
use cogzilla_pgstac::PgStac;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selection;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pgstac_ops::{
    CrsMosaicParams, Look, MosaicColormap, PartSize, PlanesTile, Window,
    burn_polygon_mask, compute_part_planes_dims, open_first_scene_cogs, polygons_of_collection,
    render_crs_bbox_mosaic,
};
use cogzilla_tiler::{OutputFormat, ResampleMode};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::Value;
use std::sync::Arc;
pub(super) struct PartImageSpec<'a> {
    pub(super) source: MosaicSource<'a>,
    pub(super) geometry: &'a Value,
    pub(super) searched: Option<&'a Value>,
    pub(super) bbox: [f64; 4],
    pub(super) mask: Option<&'a PolygonMask>,
    pub(super) size: PartSize,
    pub(super) ext: Option<&'a str>,
}

pub(super) async fn part_image(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    spec: &PartImageSpec<'_>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    part_image_of(ctx, pg, spec, pq, pairs, None).await
}

pub(super) async fn part_image_of(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    spec: &PartImageSpec<'_>,
    mut pq: ParsedQuery,
    pairs: &[(String, String)],
    output_dtype: Option<SampleType>,
) -> Resp {
    let PartImageSpec {
        source,
        geometry,
        searched,
        bbox,
        mask,
        size,
        ext,
    } = *spec;
    let res: Result<Resp, Resp> = async {
        if let Some(resp) = format_error(ext) { return Err(resp); }
        let index = normalized_index_as_band_math(&mut pq, ext);
        let tiff = matches!(ext.or(pq.format_param.as_deref()), Some("tif" | "tiff")) && pq.algorithm.is_none();
        let ext = if tiff { Some("npy") } else { ext };
        pq.errors.retain(|e| !own_size_error(e));
        let mut query = check_mosaic_query(&pq, pairs)?;
        let nearest = query.resampling == ResampleMode::Nearest && query.reproject == ResampleMode::Nearest;
        let planes_can = planes_read_all(&pq, &query);
        let custom = pq
            .custom_colormap_json
            .as_deref()
            .map(|j| MosaicColormap::parse_with_options(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
            .transpose()
            .map_err(|e| engine_error(&e))?
            .flatten();
        let array = matches!(ext.or(pq.format_param.as_deref()), Some("npy"));
        let planes_needed = wants_planes(&pq, &query) || custom.is_some() || pq.nodata.is_some() || (array && pq.algorithm.is_none());
        let planes_preferred = nearest && pq.algorithm.is_none() && planes_can;

        let (given_crs, given_epsg) = resolve_coord_crs(&pq, pairs)?;
        let (drawn_crs, drawn_epsg) = resolve_dst_crs(pairs, (given_crs.clone(), given_epsg))?;
        let (mercator, arbitrary_crs) = (drawn_epsg == 3857, drawn_epsg != 4326 && drawn_epsg != 3857);
        let expression = pq.expr_raw.clone();
        let names = if !query.named_bands.is_empty() || (planes_needed && !arbitrary_crs) { expression_names(&pq, &query)? } else { renderer_assets(&mut pq, &query)? };
        if given_epsg != 4326 && mask.is_some() {
            return Err(detail(StatusCode::BAD_REQUEST, format!("coord_crs 'epsg:{given_epsg}' is not supported for a posted shape (use epsg:4326)")));
        }
        let Some((in_degrees, bbox)) = resolve_pg_part_bboxes(
            bbox, given_epsg, &given_crs, drawn_epsg, &drawn_crs, mask.is_some(),
        )? else { return Ok(no_content()); };
        let own_geometry = (given_epsg != 4326).then(|| bbox_polygon(in_degrees));
        let geometry = searched.or(own_geometry.as_ref()).unwrap_or(geometry);
        if mercator && mask.is_some() && !(planes_can && pq.algorithm.is_none()) {
            return Err(detail(StatusCode::BAD_REQUEST, "dst_crs 'epsg:3857' is not drawn for a posted shape with `algorithm`, or with band math only the renderer reads"));
        }
        let explicit = ext.map(str::to_string).or_else(|| pq.format_param.clone());
        let format = explicit.as_deref().map(|e| parse_pq_ext_format(e, &pq)).transpose().map_err(|e| engine_error(&e))?;
        if matches!(format, Some((OutputFormat::RawF32, _))) {
            return Err(detail(StatusCode::BAD_REQUEST, "bare arrays are not written on pgSTAC bbox and feature routes; ask for `.npy`"));
        }
        let whole_box = matches!(format, Some((OutputFormat::Jpeg { .. }, _))) && pq.rescale.is_empty();
        let mask = (!whole_box).then_some(mask).flatten();
        let grid = if mercator || arbitrary_crs || pq.nodata.is_some() { None } else { part_grid(size, bbox) };
        let items = pixel_items(ctx, pg, &PixelItemsQuery { geometry, source, limits: query.limits, names: &names, grid, lookup: query.lookup }).await.map_err(|e| db_error(&e))?;
        if items.is_empty() { return Ok(no_content()); }
        if !query.named_bands.is_empty() {
            query.bind_scene_bands(&items)?;
            if arbitrary_crs { renderer_assets(&mut pq, &query)?; }
        }
        let scenes = collect_scenes(&items, &names)?;

        let engine = ctx.engine;
        let made: (Bytes, &'static str) = async {
            let formula = pq.color_formula.as_deref().map(cogzilla_tiler::ColorFormula::parse).transpose().map_err(|e| TilerError::BadRequest(e.to_string()))?;
            let (first, alpha) = open_first_scene_cogs(&engine.tiler, &scenes[0], pq.nodata).await?;
            if mercator && alpha && !planes_needed && mask.is_some() {
                return Err(TilerError::BadRequest("dst_crs 'epsg:3857' is not supported for a posted shape over a raster with an alpha band, or of two bands or more than three asked for whole".into()));
            }
            if arbitrary_crs && !cogzilla_tiler::mosaic::engine::on_one_grid(&first) {
                return Err(TilerError::BadRequest(format!("multi-asset scenes on different grids are not supported with dst_crs 'epsg:{drawn_epsg}'")));
            }
            let renderer_in_mercator = mercator && mask.is_none() && !planes_needed && (pq.algorithm.is_some() || !planes_can || alpha);
            if !arbitrary_crs && ((mercator && !renderer_in_mercator) || planes_needed || !cogzilla_tiler::mosaic::engine::on_one_grid(&first) || (planes_preferred && !alpha)) {
                if pq.algorithm.is_some() { return Err(TilerError::BadRequest("`algorithm` is not supported with these assets and options yet".into())); }
                let (w, h) = compute_part_planes_dims(&engine.tiler, &first, mercator, size, bbox)?;
                let job = PlanesTile {
                    assets: query.assets.clone(), as_band: query.asset_as_band, expression: expression.clone(),
                    selection: query.selection.unwrap_or(Selection::First), quality_expr: query.quality_expr.clone(),
                    resampling: query.resampling, reproject: query.reproject, nodata: pq.nodata, array,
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
                let made = job.picture(&engine.tiler, &scenes, w as usize, h as usize, &look, |widest, math| {
                    output_dtype.unwrap_or_else(|| job.array_kind(widest, math))
                }).await?;
                if tiff {
                    return cogzilla_tiler::output::finalize::finalize_staged(
                        cogzilla_tiler::output::finalize::StagedInput::Npy {
                            bytes: made.0,
                            width: w as u32,
                            height: h as u32,
                        },
                        cogzilla_tiler::output::finalize::FinalDestination::GeoTiff {
                            grid: cogzilla_tiler::output::finalize::FinalGrid {
                                width: w as u32,
                                height: h as u32,
                                bbox,
                                epsg: drawn_epsg,
                                return_mask: pq.return_mask,
                                tiff_options: pq.geotiff_write_options(),
                            },
                            nodata: None,
                        },
                    );
                }
                return Ok(made);
            }
            let custom_lut = pq
                .custom_colormap_json
                .as_deref()
                .map(|j| cogzilla_tiler::plan::dims::parse_custom_colormap(
                    j,
                    !pq.rescale.is_empty(),
                    cogzilla_tiler::plan::dims::colormap_json_kind(pq.colormap_type_linear, pq.colormap_space),
                ))
                .transpose()
                .map_err(|e| TilerError::BadRequest(e.to_string()))?
                .flatten();
            let params = CrsMosaicParams {
                scenes: &scenes, bbox, dst_crs: &drawn_crs, dst_epsg: drawn_epsg, fixed_dims: None, size, mask,
                asset_as_band: query.asset_as_band, resampling: query.resampling, reproject: query.reproject,
                selection: query.selection, quality_expr: query.quality_expr.as_deref(), nodata: pq.nodata,
                unscale: pq.unscale, colormap_explicit: pq.colormap_explicit, custom_lut: custom_lut.as_ref(),
                color_formula: pq.color_formula.as_deref(), has_rescale: !pq.rescale.is_empty(),
                want_array: array, tiff, has_expr: expression.is_some(), has_algorithm: pq.algorithm.is_some(), format,
                explicit_jpg: explicit.as_deref() == Some("jpg"), jpeg_quality: pq.jpeg_quality,
                return_mask: pq.return_mask, geotiff_opts: pq.geotiff_write_options(), tiff_raw_values: false,
                style: to_style_inputs(&pq), output_dtype, array_rule: ArrayRule::of(&pq), array_expr: expression.as_deref(),
            };
            render_crs_bbox_mosaic(&engine.tiler, &params).await
        }.await.map_err(|e| engine_error(&e))?;

        let (body, content_type) = made;
        let mut resp = Response::new(crate::http::RespBody::Full(Full::new(body)));
        resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        Ok(placed_as(resp, bbox, drawn_epsg, query_value(pairs, "dst_crs").or_else(|| query_value(pairs, "coord_crs"))))
    }.await;
    match res {
        Ok(r) | Err(r) => r,
    }
}

pub(super) async fn feature_image(
    ctx: &Ctx<'_>,
    pg: &PgStac,
    source: MosaicSource<'_>,
    rest: &[&str],
    body: Option<&Bytes>,
    pq: ParsedQuery,
    pairs: &[(String, String)],
) -> Resp {
    let (size, ext) = match parse_feature_path(rest, pairs) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let geojson = match parse_feature_body(body) {
        Ok(g) => g,
        Err(r) => return r,
    };
    let (mask, bbox) = match PolygonMask::from_geojson(&polygons_of_collection(&geojson)) {
        Ok(m) => m,
        Err(e) => return engine_error(&e.into()),
    };
    let mask_opt = pq.shape_mask.then_some(&mask);
    let geom = bbox_polygon(bbox);
    part_image(
        ctx,
        pg,
        &PartImageSpec {
            source,
            geometry: &geom,
            searched: None,
            bbox,
            mask: mask_opt,
            size,
            ext,
        },
        pq,
        pairs,
    )
    .await
}
