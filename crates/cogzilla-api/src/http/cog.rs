//! Thin `/cog/*` HTTP route family handler backed by [`CogReader`] / [`MultiCogReader`]
//! (`DatasetReader`) for tile, bbox, preview, map, point, and bounds queries, delegating
//! COG analytics, STAC-item assembly, and DEM stats to `cogzilla-tiler`.

use crate::api::metadata::build_tilejson_with_ortho;
use crate::engine::{RenderStyle, TileEngine};
use crate::http::array_resolve::{ArrayAsked, array_asked, cog_array_in_its_type_opened};
use crate::http::band_request::{
    BboxDimsQuery, apply_unscale_cogs, build_render_style, resolve_bbox_query_dims_with_ortho,
    resolve_resample,
};
use crate::http::format::{
    FormatRequest, FormatSource, GEOTIFF_CONTENT_TYPE, default_bands, target_grid_cog,
    widest_sample_type,
};
use crate::http::geo::{
    bbox_to_wgs84, cog_native_epsg_and_bounds, coord_to_lonlat,
    dataset_native_crs_and_bounds_with_ortho, tile_intersects_cog_with_ortho,
};
use crate::http::ogc::{
    FinalizeOutputSpec, OutputStyleSpec, PreparedRenderStyle, PreparedStyleSpec, TileRequestParams,
    apply_source_point_filters, build_resolved_style_for_output,
    build_resolved_tile_request_for_tms, build_stats_options, build_stats_options_with_bands,
    build_wmts_params, effective_bbox_max_size, finalize_prepared_render_style, lookup_tms_or_404,
    method_not_allowed_resp, ogc_tileset_resp, ogc_tilesets_list_resp, reads_type,
    resolve_geotiff_nodata, utc_now_rfc3339,
};
use crate::http::parsing::{
    ParsedTilePath, apply_info_bounds_crs_with_native, apply_tilejson_overrides, parse_bbox4,
    parse_point_coord, parse_pq_ext_format, parse_tile_path, parse_wxh_ext, percent_decode,
    project_bounds_to_crs, query_key, resolve_input_bbox, resolve_query_dims_f64,
    resolve_zoom_range, set_info_geojson_footprint_from_properties,
};
use crate::http::query::ParsedQuery;
use crate::http::query::parse_bool_encoded as parse_bool_param;
use crate::http::request_helpers::{
    CogSource, TileGridPlan, build_tile_geobox, ensure_sources_fresh_for_cache, open_query_urls,
    open_query_urls_exact, plain_resp, read_feature_polygon_mask, read_limited_body,
    resolve_custom_lut,
};
use crate::http::responses::{
    TileGeoOpts, attach_geo_headers, attach_tile_geo_headers_opts, error_to_http_response,
    json_payload_ok, to_http_response, to_http_response_cached,
};
use crate::http::stac::helpers::{resolve_bbox_dst_crs, resolve_feature_target};
use crate::http::wms::handle_cog_wms;
use crate::http::{RequestCtx, Resp};
use crate::http::{analytics, contours, viewshed};
use crate::stats::{
    build_wmts_capabilities, build_wmts_capabilities_multi, compute_f32_band_stats,
};
use bytes::Bytes;
use cogzilla_tiler::GeoBox;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::analytics::{
    CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats,
    resolve_cog_map_crs_and_bboxes,
};
use cogzilla_tiler::bbox::{BboxStatsRequest, render_bbox_stats_in_crs};
use cogzilla_tiler::geo::dataset_native_crs_and_bounds_resolved;
use cogzilla_tiler::metadata::{
    build_cog_info_geojson_resolved, build_cog_info_resolved, build_cog_validate,
    resolve_metadata_rpc,
};
use cogzilla_tiler::ortho::{cog_tms_zoom_range_resolved, resolve_cog_rpc_with_terrain};
use cogzilla_tiler::output::select::DefaultBands;
use cogzilla_tiler::point_batch::{
    PointBands, cog_band_descriptions_for_names, stacked_band_descriptions,
};
use cogzilla_tiler::statistics::compute_cog_stack_statistics;
use cogzilla_tiler::{
    CogReader, DatasetReader, MultiCogReader, PointOpts, RenderPath, RenderPlan, TilerOutputFormat,
};
use cogzilla_tiler::{OutputFormat, ResampleMode};
use hyper::{Method, Request, StatusCode};
use std::sync::Arc;

pub(super) mod bake;

fn cog_reader(
    engine: &TileEngine,
    cog: &Arc<cogzilla_tiler::OpenedCog>,
) -> CogReader<cogzilla_tiler::CogStore> {
    CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog))
}

/// Normalize `?nodata=` to `None` when it already matches every opened COG's own nodata
/// (including `NaN` on a COG with no declared nodata), keeping downstream fused/passthrough
/// fast paths active.
pub(super) fn effective_nodata_override(
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    nodata: Option<f64>,
) -> Option<f64> {
    let nd = nodata?;
    let all_match = !cogs.is_empty()
        && cogs.iter().all(
            |c| match c.index.nodata_f64.or(c.index.nodata.map(f64::from)) {
                // Beside a mask the file's value only applies when the caller names it.
                Some(own) => {
                    !c.index.ifds.iter().any(|ifd| c.mask_replaces_nodata(ifd))
                        && (own == nd || (own.is_nan() && nd.is_nan()))
                }
                None => nd.is_nan(),
            },
        );
    if all_match { None } else { Some(nd) }
}

async fn cog_bounds(
    engine: &TileEngine,
    cog: &Arc<cogzilla_tiler::OpenedCog>,
    ortho: &cogzilla_tiler::OrthoOptions,
) -> Result<[f64; 4], TilerError> {
    Ok(cog_reader(engine, cog)
        .info_with_terrain(ortho)
        .await?
        .bounds_wgs84)
}

type NativeCrsAndBounds = (cogzilla_tiler::CrsModel, Option<u16>, [f64; 4]);

/// WGS84 bounds and, unless GCP-warped, the native CRS and bounds, from one sensor model.
fn cog_extents(
    engine: &TileEngine,
    cog: &Arc<cogzilla_tiler::OpenedCog>,
    rpc: Option<cogzilla_tiler::ortho::ResolvedCogRpc>,
) -> Result<([f64; 4], Option<NativeCrsAndBounds>), TilerError> {
    let native = if cog.index.full_res().gcp_poly.is_some() {
        None
    } else {
        Some(dataset_native_crs_and_bounds_resolved(
            &engine.tiler,
            cog,
            rpc.as_ref(),
        )?)
    };
    let wgs84 = cog_reader(engine, cog).info_resolved(rpc)?.bounds_wgs84;
    Ok((wgs84, native))
}

pub(in crate::http) async fn render_cogs_with_plan(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<Bytes, TilerError> {
    Ok(
        render_cogs_with_plan_and_receipt(engine, cogs, geobox, plan)
            .await?
            .0,
    )
}

pub(in crate::http) async fn render_cogs_with_plan_and_receipt(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(Bytes, cogzilla_tiler::ExecutionReceipt), TilerError> {
    let (out, receipt) = if cogs.len() == 1 {
        cog_reader(engine, &cogs[0])
            .render_with_receipt(geobox, plan)
            .await?
    } else {
        MultiCogReader::new(Arc::clone(&engine.tiler), cogs.to_vec())
            .render_with_receipt(geobox, plan)
            .await?
    };
    engine.stats.record_receipt(receipt);
    if plan.custom_algorithm.is_none() {
        debug_assert_ne!(out.path, RenderPath::Generic);
    }
    Ok((out.bytes, receipt))
}

struct PreparedCogRender {
    cogs: Vec<Arc<cogzilla_tiler::OpenedCog>>,
    render: PreparedRenderStyle,
    ortho: cogzilla_tiler::ortho::OrthoOptions,
}

struct BboxRenderTarget {
    bbox: [f64; 4],
    crs: cogzilla_tiler::CrsModel,
    w: u32,
    h: u32,
}

impl PreparedCogRender {
    fn resolve_dims(
        &self,
        engine: &TileEngine,
        pq: &ParsedQuery,
        cog: &cogzilla_tiler::OpenedCog,
        (dst_crs, wgs_bbox, dst_bbox): (&cogzilla_tiler::CrsModel, [f64; 4], [f64; 4]),
        max_dim: u32,
        explicit_dims: Option<(u32, u32)>,
    ) -> (u32, u32) {
        explicit_dims.unwrap_or_else(|| {
            resolve_bbox_query_dims_with_ortho(
                engine,
                cog,
                &BboxDimsQuery {
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                    max_dim,
                    q_w: pq.width,
                    q_h: pq.height,
                    ortho: &self.ortho,
                },
            )
        })
    }

    async fn finalize_and_retype(
        &self,
        engine: &TileEngine,
        pq: &ParsedQuery,
        data: Bytes,
        (w, h, bbox, geo_epsg): (u32, u32, [f64; 4], Option<Option<u16>>),
        cog_array: Option<ArrayAsked>,
        geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
    ) -> Result<(Bytes, &'static str), TilerError> {
        let has_typed_retype = matches!(cog_array, Some(ArrayAsked::Typed(..)));
        let (data, ct) = self.render.finalize_output(
            pq,
            self.paint(pq, data, w, h)?,
            FinalizeOutputSpec {
                out_w: w,
                out_h: h,
                out_bbox: bbox,
                out_epsg: geo_epsg.flatten().unwrap_or(4326),
                has_typed_retype,
                set_geo_meta: false,
            },
            geo_meta,
        )?;
        if let Some(epsg) = geo_epsg {
            *geo_meta = Some((bbox, epsg, false));
        }
        let data =
            cog_array_in_its_type_opened(engine, cog_array, &self.cogs, self.render.fmt, ct, data)
                .await?;
        Ok((data, ct))
    }
    fn read_format(&self, pq: &ParsedQuery) -> OutputFormat {
        if pq.colormap_2d.is_some() {
            OutputFormat::Npy
        } else {
            self.render.fmt
        }
    }

    fn paint(&self, pq: &ParsedQuery, data: Bytes, w: u32, h: u32) -> Result<Bytes, TilerError> {
        let Some(colormap) = pq.colormap_2d else {
            return Ok(data);
        };
        let (w, h) = (w as usize, h as usize);
        let rgba = paint_bivariate(&data, w * h, pq, colormap)?;
        Ok(cogzilla_tiler::encode::encode_rgba_output_colour(
            w,
            h,
            &rgba,
            self.render.fmt,
            pq.return_mask,
        ))
    }

    async fn render_bbox(
        &self,
        engine: &TileEngine,
        pq: &ParsedQuery,
        target: BboxRenderTarget,
        resample: ResampleMode,
    ) -> Result<Bytes, TilerError> {
        let geobox = GeoBox::from_bbox(target.bbox, target.crs, target.w, target.h)?;
        let mut plan = self.render.to_render_plan(
            pq,
            resample,
            effective_nodata_override(&self.cogs, pq.nodata),
            self.ortho.clone(),
        );
        plan.format = TilerOutputFormat::Raster(self.read_format(pq));
        plan.return_mask |= pq.colormap_2d.is_some();
        render_cogs_with_plan(engine, &self.cogs, &geobox, &plan).await
    }
}

async fn prepare_cog_render(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    ext_opt: Option<&str>,
    auto_fmt: bool,
) -> Result<PreparedCogRender, TilerError> {
    let ortho = pq.ortho_options();
    let cogs =
        open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let db = default_bands(&cogs);
    let (raw_fmt, ct) =
        parse_pq_ext_format(ext_opt.or(pq.format_param.as_deref()).unwrap_or("png"), pq)?;
    let st = widest_sample_type(&cogs);
    let style = if pq.colormap_2d.is_some() {
        crate::stats::auto_rescale::resolve_cog_rescale(engine, pq, &cogs, None, db, st).await?;
        cogzilla_tiler::plan::tile::build_bivariate_style(
            &crate::http::band_request::to_style_inputs(pq),
            db,
            st,
        )?
    } else {
        build_resolved_style_for_output(
            engine,
            pq,
            &cogs,
            &OutputStyleSpec {
                slot_bands: None,
                default_bands: db,
                sample_type: st,
                fmt: raw_fmt,
                ct,
            },
        )
        .await?
    };
    let render = finalize_prepared_render_style(
        pq,
        style,
        &PreparedStyleSpec {
            raw_fmt,
            ct,
            auto_fmt,
            sample_type: st,
            primary_cog: Some(&cogs[0]),
            single_source: true,
        },
    )?;
    if pq.colormap_2d.is_some() {
        cogzilla_tiler::plan::tile::validate_bivariate_output(render.fmt, render.ct)?;
    }
    Ok(PreparedCogRender {
        cogs,
        render,
        ortho,
    })
}

pub(super) async fn handle<B>(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    mut pq: ParsedQuery,
    req: Request<B>,
) -> Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix,
        if_none_match,
        ..
    } = ctx;
    let engine = Arc::clone(engine);
    let mut geo_meta: Option<([f64; 4], Option<u16>, bool)> = None;
    // Vector-field algorithms encode their own `.npy` planes (wind_png's are float (U, V), not its
    // PNG's bytes); retyping them to the algorithm's declared dtype would truncate them.
    let vector_field = pq
        .algorithm
        .as_deref()
        .and_then(cogzilla_tiler::vector_field_algorithm)
        .is_some();
    let cog_array = if vector_field {
        None
    } else {
        array_asked(&pq, sub.last())
    };
    // `vertical_datum` shifts DEM tiles and points only; elsewhere it would be silently ignored.
    if pq.vertical_datum.is_some() && !matches!(sub, ["tiles", ..] | ["point", _]) {
        return error_to_http_response(&TilerError::BadRequest(
            "vertical_datum applies to /cog/tiles and /cog/point only".into(),
        ));
    }
    if (method == Method::GET || method == Method::POST) && sub == ["statistics"] {
        return match handle_cog_statistics(
            &engine,
            &method,
            pq,
            req,
            path,
            raw_query,
            if_none_match,
        )
        .await
        {
            Ok(r) => r,
            Err(e) => error_to_http_response(&e),
        };
    }
    let res: Result<(Bytes, &'static str), TilerError> = match (method.clone(), sub) {
        (Method::GET, ["info"]) => handle_cog_info(&engine, &pq, false).await,
        (Method::GET, ["info.geojson"]) => handle_cog_info(&engine, &pq, true).await,
        (Method::GET, ["bounds"]) => {
            async {
                let ortho = pq.ortho_options();
                let cogs = open_query_urls(&engine, &pq.urls, None).await?;
                let rpc = resolve_cog_rpc_with_terrain(&engine.tiler, &cogs[0], &ortho).await?;
                let (bounds, native) = cog_extents(&engine, &cogs[0], rpc)?;
                let bounds = match pq.bounds_crs {
                    Some((ref dst, dst_epsg)) => {
                        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
                        project_bounds_to_crs(bounds, native_ref, dst, dst_epsg)?
                    }
                    None => bounds,
                };
                json_payload_ok(crate::http::geo::bounds_document(
                    bounds,
                    pq.bounds_crs.as_ref(),
                ))
            }
            .await
        }
        (Method::GET, ["validate"]) => {
            async {
                let cogs = open_query_urls(&engine, &pq.urls, None).await?;
                let url = pq.urls.first().map(String::as_str).unwrap_or("");
                let ortho = pq.ortho_options();
                json_payload_ok(
                    build_cog_validate(&engine.tiler, &cogs[0], url, pq.strict, &ortho).await?,
                )
            }
            .await
        }
        (Method::GET, ["tiles"]) => {
            async {
                let ortho = pq.ortho_options();
                let cogs = if !pq.urls.is_empty() {
                    crate::engine::tolerate_asset_failure(
                        open_query_urls(&engine, &pq.urls, None).await,
                    )?
                } else {
                    None
                };
                let bounds = match cogs {
                    Some(cogs) => match cog_bounds(&engine, &cogs[0], &ortho).await {
                        Ok(b) => Some(b),
                        // A refused or unreadable DEM must not read as "no bounds".
                        Err(e) if ortho.dem_url.is_some() => return Err(e),
                        Err(_) => None,
                    },
                    None => None,
                };
                Ok(ogc_tilesets_list_resp(
                    host,
                    forwarded_prefix,
                    "cog",
                    raw_query,
                    bounds,
                ))
            }
            .await
        }
        (Method::GET, ["tiles", tms]) => {
            handle_cog_tileset(&engine, &pq, host, forwarded_prefix, tms, raw_query).await
        }
        (Method::GET, ["tiles", _, zs, xs, ys]) | (Method::GET, ["tiles", zs, xs, ys]) => {
            let tms = if sub.len() == 5 {
                sub[1]
            } else {
                "WebMercatorQuad"
            };
            return handle_cog_tile(
                &engine,
                &pq,
                &CogTileReq {
                    tms,
                    parsed_xyz: parse_tile_path(zs, xs, ys),
                    path,
                    raw_query,
                    if_none_match,
                },
                cog_array,
                CogSource::Urls(&pq.urls),
            )
            .await;
        }
        (Method::GET, ["layer.json"]) => {
            terrain::handle_cog_layer_json(&engine, &pq, host, forwarded_prefix, raw_query).await
        }
        (Method::GET, [_, "tilejson.json"]) | (Method::GET, ["tilejson.json"]) => {
            async {
                let tms = if sub.len() == 2 {
                    sub[0]
                } else {
                    "WebMercatorQuad"
                };
                let cogs = open_query_urls(&engine, &pq.urls, None).await?;
                let mut json = build_tilejson_with_ortho(
                    &engine.tiler,
                    &cogs[0],
                    host,
                    tms,
                    raw_query,
                    &pq.ortho_options(),
                )
                .await?;
                apply_tilejson_overrides(&mut json, &pq, host, "cog", tms, raw_query);
                json_payload_ok(json)
            }
            .await
        }
        (Method::GET, [_, "map.html"])
        | (Method::GET, ["map.html"])
        | (Method::GET, ["viewer"]) => {
            let tms = if sub.len() == 2 {
                sub[0]
            } else {
                "WebMercatorQuad"
            };
            crate::http::ogc::map_viewer(forwarded_prefix, "cog", tms, raw_query)
        }
        (Method::GET, ["stac"]) => handle_cog_stac(&engine, &pq, raw_query).await,
        (Method::GET, ["map"]) => handle_cog_map(&engine, &mut pq, cog_array, &mut geo_meta).await,
        (Method::GET, ["wms"]) => {
            return handle_cog_wms(&engine, host, raw_query, &pq, if_none_match).await;
        }
        (Method::GET, [_, "WMTSCapabilities.xml"]) | (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_cog_wmts(
                &engine,
                &pq,
                host,
                raw_query,
                (sub.len() == 2).then_some(sub[0]),
            )
            .await
        }
        (Method::POST, ["points"]) => {
            async {
                analytics::handle_cog_points(
                    &engine,
                    &pq,
                    &read_limited_body(req.into_body()).await?,
                )
                .await
            }
            .await
        }
        (Method::POST, ["profile"]) => {
            async {
                analytics::handle_cog_profile(
                    &engine,
                    &pq,
                    raw_query,
                    &read_limited_body(req.into_body()).await?,
                )
                .await
            }
            .await
        }
        (Method::GET, ["contours"]) => contours::handle_cog_contours(&engine, &pq).await,
        (Method::GET, [v]) if *v == "viewshed" || v.starts_with("viewshed.") => {
            async {
                let (data, ct) = viewshed::handle_cog_viewshed(
                    &engine,
                    &pq,
                    raw_query,
                    v.strip_prefix("viewshed."),
                )
                .await?;
                let data = if let Some(asked) = cog_array {
                    asked.fallback(data, ParsedQuery::geotiff_write_options)?
                } else {
                    data
                };
                Ok((data, ct))
            }
            .await
        }
        (Method::GET, ["point", coord]) => handle_cog_point(&engine, &pq, coord).await,
        (Method::GET, [p]) if *p == "preview" || p.starts_with("preview.") => {
            handle_cog_preview(
                &engine,
                &mut pq,
                p.strip_prefix("preview."),
                None,
                cog_array,
                &mut geo_meta,
            )
            .await
        }
        (Method::GET, ["preview", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                handle_cog_preview(
                    &engine,
                    &mut pq,
                    ext_opt,
                    Some((w, h)),
                    cog_array,
                    &mut geo_meta,
                )
                .await
            }
            Err(e) => Err(TilerError::BadRequest(e.to_string())),
        },
        (Method::GET, ["bbox", bbox_seg]) => match parse_bbox4(bbox_seg) {
            Some((raw_bbox, ext_opt)) => {
                handle_cog_bbox(
                    &engine,
                    &mut pq,
                    raw_bbox,
                    ext_opt,
                    None,
                    cog_array,
                    &mut geo_meta,
                )
                .await
            }
            None => Err(TilerError::BadRequest(
                "expected /cog/bbox/{minx},{miny},{maxx},{maxy}.{ext}".into(),
            )),
        },
        (Method::GET, ["bbox", bbox_seg, dims_ext]) => {
            match (parse_bbox4(bbox_seg), parse_wxh_ext(dims_ext)) {
                (Some((raw_bbox, _)), Ok((w, h, ext_opt))) => {
                    handle_cog_bbox(
                        &engine,
                        &mut pq,
                        raw_bbox,
                        ext_opt,
                        Some((w, h)),
                        cog_array,
                        &mut geo_meta,
                    )
                    .await
                }
                (None, _) => Err(TilerError::BadRequest("invalid bbox coordinates".into())),
                (_, Err(e)) => Err(TilerError::BadRequest(e.to_string())),
            }
        }
        (Method::POST, [f]) if *f == "feature" || f.starts_with("feature.") => {
            handle_cog_feature(
                &engine,
                &mut pq,
                req,
                f.strip_prefix("feature."),
                None,
                cog_array,
                &mut geo_meta,
            )
            .await
        }
        (Method::POST, ["feature", dims_ext]) => match parse_wxh_ext(dims_ext) {
            Ok((w, h, ext_opt)) => {
                handle_cog_feature(
                    &engine,
                    &mut pq,
                    req,
                    ext_opt,
                    Some((w, h)),
                    cog_array,
                    &mut geo_meta,
                )
                .await
            }
            Err(e) => Err(TilerError::BadRequest(e.to_string())),
        },
        (_, ["statistics"]) => return method_not_allowed_resp("GET, POST, HEAD"),
        (_, [f]) if *f == "feature" || f.starts_with("feature.") => {
            return method_not_allowed_resp("POST");
        }
        (_, [v]) if *v == "viewshed" || v.starts_with("viewshed.") => {
            return method_not_allowed_resp("GET, HEAD");
        }
        (_, ["feature", _]) | (_, ["points"]) | (_, ["profile"]) => {
            return method_not_allowed_resp("POST");
        }
        (
            _,
            ["info"]
            | ["info.geojson"]
            | ["bounds"]
            | ["validate"]
            | ["stac"]
            | ["tiles"]
            | ["tiles", ..]
            | ["contours"]
            | ["point", _]
            | ["preview", ..]
            | ["bbox", ..]
            | ["map"]
            | ["wms"]
            | ["viewer"]
            | ["layer.json"]
            | ["tilejson.json"]
            | [_, "tilejson.json"]
            | ["map.html"]
            | [_, "map.html"]
            | ["WMTSCapabilities.xml"]
            | [_, "WMTSCapabilities.xml"],
        ) => {
            return method_not_allowed_resp("GET, HEAD");
        }
        _ => Err(TilerError::NotFound(path.to_string())),
    };
    let mut resp = to_http_response(&engine, res, if_none_match);
    if let Some((bbox, epsg, is_crs84)) = geo_meta {
        attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
    }
    resp
}

async fn handle_cog_info(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    as_geojson: bool,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let rpc = resolve_metadata_rpc(&engine.tiler, &cogs[0], &ortho).await?;
    let mut json = if as_geojson {
        build_cog_info_geojson_resolved(&engine.tiler, &cogs[0], rpc.as_ref())?
    } else {
        build_cog_info_resolved(&engine.tiler, &cogs[0], rpc.as_ref())?
    };
    if pq.bounds_crs.is_some() {
        let (wgs84, native) = cog_extents(engine, &cogs[0], rpc)?;
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        let target = if as_geojson {
            &mut json["properties"]
        } else {
            &mut json
        };
        apply_info_bounds_crs_with_native(target, wgs84, native_ref, pq.bounds_crs.as_ref())?;
        if as_geojson {
            set_info_geojson_footprint_from_properties(&mut json, pq.bounds_crs.as_ref());
        }
    }
    Ok((
        Bytes::from(json.to_string()),
        if as_geojson {
            "application/geo+json"
        } else {
            "application/json"
        },
    ))
}

async fn handle_cog_tileset(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let tms_def = lookup_tms_or_404(tms)?;
    let cogs = if !pq.urls.is_empty() {
        crate::engine::tolerate_asset_failure(open_query_urls(engine, &pq.urls, None).await)?
    } else {
        None
    };
    let mut extent = None;
    if let Some(cogs) = &cogs {
        let answer = async {
            let rpc = resolve_cog_rpc_with_terrain(&engine.tiler, &cogs[0], &ortho).await?;
            let info = cog_reader(engine, &cogs[0]).info_resolved(rpc.clone())?;
            let zooms = if tms == "WebMercatorQuad" {
                Ok((info.minzoom, info.maxzoom))
            } else {
                cog_tms_zoom_range_resolved(&engine.tiler, &cogs[0], tms, rpc.as_ref())
            };
            Ok::<_, TilerError>(zooms.ok().map(|z| (info.bounds_wgs84, z)))
        };
        match answer.await {
            Ok(found) => extent = found,
            // A refused or unreadable DEM must not read as "no bounds".
            Err(e) if ortho.dem_url.is_some() => return Err(e),
            Err(_) => {}
        }
    }
    let (bounds, minz, maxz) = if let Some((bounds, (dmin, dmax))) = extent {
        let (mn, mx) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        (Some(bounds), Some(mn), Some(mx))
    } else {
        (None, pq.minzoom, pq.maxzoom)
    };
    Ok(ogc_tileset_resp(
        host,
        forwarded_prefix,
        "cog",
        tms_def,
        raw_query,
        bounds,
        minz,
        maxz,
    ))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CogTileReq<'a> {
    pub(super) tms: &'a str,
    pub(super) parsed_xyz: Option<ParsedTilePath<'a>>,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) if_none_match: Option<&'a str>,
}

pub(super) async fn handle_cog_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    req: &CogTileReq<'_>,
    cog_array: Option<ArrayAsked>,
    source: CogSource<'_>,
) -> Resp {
    let CogTileReq {
        tms,
        parsed_xyz,
        path,
        raw_query,
        if_none_match,
    } = *req;
    // Shifted heights depend on the grid files too: a changed network grid gets new keys.
    // `path` already carries the `Accept` salt (applied once in dispatch), hence `Off` here.
    let grids_gen = pq
        .vertical_datum
        .map(|_| engine.tiler.shift_grids().generation());
    let cache_key = crate::http::accept::TileVariantKey::new(
        path,
        &crate::http::accept::Negotiation::Off,
        grids_gen,
    )
    .cache_key(raw_query);
    // When the encoded tile cache is enabled, validate freshness before looking up a warm entry
    // so overwritten/deleted local files and TTL-expired remote sources invalidate cached tiles.
    // When tile caching is disabled (max_bytes == 0), every request renders via `open_query_urls`,
    // which already checks freshness on `open_uri` — skipping `ensure_uris_fresh` avoids a
    // duplicate stat/freshness check per tile request.
    // Reject impossible raster tile coords/scales/formats BEFORE freshness checks or opening
    // sources (#3355), while preserving missing-URL 400 precedence.
    let is_special_tile = matches!(
        parsed_xyz,
        Some((_, _, _, None, Some("terrain")))
            | Some((_, _, _, _, Some("mvt" | "pbf" | "geojson")))
    );
    if !is_special_tile {
        if let CogSource::Urls(urls) = source
            && urls.is_empty()
        {
            return error_to_http_response(&TilerError::BadRequest(
                "missing required 'url' query parameter".into(),
            ));
        }
        let Some((z, x, y, sc, ext)) = parsed_xyz else {
            return error_to_http_response(&TilerError::BadRequest(
                "invalid z/x/y tile coord".into(),
            ));
        };
        if let Err(e) = crate::http::ogc::prevalidate_tile_grid_for_tms(
            pq,
            TileCoord::new(z, x, y),
            sc,
            ext,
            tms,
        ) {
            return error_to_http_response(&e);
        }
    }
    if let CogSource::Urls(urls) = source
        && engine.tile_cache.max_bytes() > 0
        && let Err(e) = ensure_sources_fresh_for_cache(engine, urls, pq.dem_url.as_deref()).await
    {
        return error_to_http_response(&TilerError::Io(e));
    }
    if pq.vertical_datum.is_some()
        && let Some((_, _, _, _, Some(ext))) = parsed_xyz
        && (ext == "terrain" || cogzilla_tiler::vector::VectorTileFormat::from_ext(ext).is_some())
    {
        return error_to_http_response(&TilerError::BadRequest(format!(
            "vertical_datum is not supported for .{ext} tiles"
        )));
    }
    if let Some((z, x, y, None, Some("terrain"))) = parsed_xyz {
        let cached = engine
            .tile_cache
            .get_or_render(cache_key, || {
                Box::pin(terrain::handle_cog_terrain_tile(
                    engine, pq, raw_query, tms, z, x, y,
                ))
            })
            .await;
        return to_http_response_cached(engine, cached, if_none_match);
    }
    if let Some((z, x, y, sc, Some(ext))) = parsed_xyz
        && let Some(vfmt) = cogzilla_tiler::vector::VectorTileFormat::from_ext(ext)
    {
        let cached = engine
            .tile_cache
            .get_or_render(cache_key, || {
                Box::pin(contours::handle_cog_vector_tile(
                    engine,
                    pq,
                    tms,
                    TileCoord::new(z, x, y),
                    sc,
                    vfmt,
                    source,
                ))
            })
            .await;
        return to_http_response_cached(engine, cached, if_none_match);
    }
    let geo_opts = TileGeoOpts::from_pq(pq);
    let leader_receipt_slot = Arc::new(std::sync::Mutex::new(None));
    let leader_receipt_capture = Arc::clone(&leader_receipt_slot);
    let cached = engine
        .tile_cache
        .get_or_render_with_disposition(cache_key, || {
            Box::pin(render_cog_raster_tile(
                engine,
                pq.clone(),
                req,
                cog_array,
                source,
                leader_receipt_capture,
            ))
        })
        .await;
    let (cached_tile, disp) = match cached {
        Ok((tile, disp)) => (Ok(tile), Some(disp)),
        Err(e) => (Err(e), None),
    };
    let mut resp = to_http_response_cached(engine, cached_tile, if_none_match);
    if let Some(disp) = disp {
        let leader_receipt = *leader_receipt_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        resp.extensions_mut()
            .insert(super::finalize::RequestDiagnostics {
                cache: Some(disp),
                leader_receipt,
            });
    }
    if let Some((z, x, y, sc, _)) = parsed_xyz {
        attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, sc, geo_opts);
    }
    resp
}

async fn render_cog_raster_tile(
    engine: &Arc<TileEngine>,
    mut pq: ParsedQuery,
    req: &CogTileReq<'_>,
    cog_array: Option<ArrayAsked>,
    source: CogSource<'_>,
    leader_receipt: Arc<std::sync::Mutex<Option<cogzilla_tiler::ExecutionReceipt>>>,
) -> Result<(Bytes, &'static str, Option<String>), TilerError> {
    let cog_has_typed_retype = matches!(cog_array, Some(ArrayAsked::Typed(..)));
    let CogTileReq {
        tms,
        parsed_xyz,
        raw_query,
        ..
    } = *req;
    let Some((z, x, y, sc, ext)) = parsed_xyz else {
        return Err(TilerError::BadRequest("invalid z/x/y tile coord".into()));
    };
    crate::http::ogc::prevalidate_tile_grid_for_tms(&pq, TileCoord::new(z, x, y), sc, ext, tms)?;
    let cogs = source
        .open(engine, pq.nodata, pq.nodata_i64, pq.nodata_u64)
        .await?;
    let db = default_bands(&cogs);
    let st = widest_sample_type(&cogs);
    let vector_alg = pq
        .algorithm
        .as_deref()
        .and_then(cogzilla_tiler::vector_field_algorithm);
    pq.vector_field_route = true;
    let (treq, ct, auto_etag) = build_resolved_tile_request_for_tms(
        engine,
        &mut pq,
        &cogs,
        None,
        &TileRequestParams {
            tile: TileCoord::new(z, x, y),
            scale_opt: sc,
            ext_opt: ext,
            default_bands: db,
            sample_type: st,
        },
        tms,
        true,
    )
    .await?;
    if let Some(alg) = vector_alg {
        crate::http::vector_field::check_output(alg, treq.format, ct)?;
    }
    let vector_fmt = vector_alg.map(|alg| (alg, treq.format));
    // A 2D colormap paints the two channels itself: never an indexed or 16-bit PNG.
    let bivariate_fmt = pq.colormap_2d.map(|_| (treq.format, ct));
    let rf = FormatRequest::from_request(ext, &pq, (treq.format, ct)).resolve(&FormatSource {
        pq: &pq,
        source_cog: Some(&cogs[0]),
        style: &treq.style,
        sample_type: st,
        allow_f64: true,
        will_retype: cog_has_typed_retype,
    })?;
    let ortho = pq.ortho_options();
    // Registered tiles historically render empty coverage outside the scene.
    if matches!(source, CogSource::Urls(_)) {
        let mut any_intersects = false;
        for c in &cogs {
            if tile_intersects_cog_with_ortho(
                engine,
                c,
                tms,
                TileCoord::new(z, x, y),
                pq.buffer,
                treq.tile_size,
                &ortho,
            )? {
                any_intersects = true;
                break;
            }
        }
        if !any_intersects {
            let b = cog_bounds(engine, &cogs[0], &ortho)
                .await
                .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
            return Err(TilerError::OutOfBounds(format!(
                "Tile {tms}/{z}/{x}/{y} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                b[0], b[1], b[2], b[3]
            )));
        }
    }

    let vertical = match pq.vertical_datum {
        Some(d) => Some((
            d,
            crate::http::vertical::tile_elevation_output(&pq, &rf)?,
            crate::http::vertical::elevation_band(&pq, &cogs)?,
        )),
        None => None,
    };
    let custom_lut = resolve_custom_lut(&pq, &cogs[0], &treq.style)?;
    let cf = pq.parse_color_formula()?;
    let tms_def = cogzilla_tiler::lookup_tms(tms)
        .ok_or_else(|| TilerError::BadRequest(format!("unsupported TMS '{tms}'")))?;

    let TileGridPlan {
        geobox,
        buffer_px,
        out_dim,
        out_bbox,
    } = build_tile_geobox(tms_def, tms, z, x, y, treq.tile_size, pq.buffer)?;

    let mut plan = RenderPlan {
        style: treq.style.clone(),
        format: if rf.is_auto() {
            TilerOutputFormat::Auto
        } else {
            TilerOutputFormat::Raster(rf.render_fmt())
        },
        resample: treq.resample,
        unscale: pq.unscale,
        nodata_override: effective_nodata_override(&cogs, pq.nodata),
        return_mask: pq.return_mask,
        buffer_px,
        custom_colormap: custom_lut,
        custom_algorithm: pq.custom_algorithm_invocation(),
        color_formula: cf,
        ortho,
    };
    if let Some((alg, fmt)) = vector_fmt {
        let (out, ct) = crate::http::vector_field::render_cog_vector_tile(
            engine,
            &cogs,
            tms_def,
            (tms, z, x, y, treq.tile_size),
            pq.buffer,
            plan,
            &pq,
            alg,
            fmt,
            async |geobox, plan| render_cogs_with_plan(engine, &cogs, &geobox, &plan).await,
        )
        .await?;
        return Ok((out, ct, auto_etag));
    }
    if let (Some(colormap), Some((fmt, ct))) = (pq.colormap_2d, bivariate_fmt) {
        let (fmt, ct) = if fmt == OutputFormat::RawRgba {
            (OutputFormat::Png, "image/png")
        } else {
            (fmt, ct)
        };
        let side = out_dim as usize;
        let rgba =
            render_bivariate_rgba(engine, &cogs, &geobox, side * side, plan, &pq, colormap).await?;
        let out = cogzilla_tiler::encode::encode_rgba_output_colour(
            side,
            side,
            &rgba,
            fmt,
            pq.return_mask,
        );
        return Ok((out, ct, auto_etag));
    }
    if rf.is_auto()
        && cogs.len() == 1
        && plan.custom_algorithm.is_none()
        && plan.custom_colormap.is_none()
        && let Some(out) = cog_reader(engine, &cogs[0])
            .try_auto_jpeg_passthrough(&geobox, &plan)
            .await?
    {
        let receipt = cogzilla_tiler::ExecutionReceipt::passthrough();
        engine.stats.record_receipt(receipt);
        *leader_receipt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(receipt);
        return Ok((out.bytes, out.content_type, auto_etag));
    }
    if rf.is_auto() {
        plan.format = TilerOutputFormat::Raster(rf.render_fmt());
    }
    if let Some(scheduler) = &engine.metatiles
        && let [cog] = &cogs[..]
        // A variable-width matrix can assign several x coordinates to the same footprint.
        && tms_def.matrix(z).is_some_and(|m| m.variable_matrix_widths.is_empty())
        && pq.buffer == 0.0 && vertical.is_none() && plan.ortho.dem_url.is_none() && plan.custom_algorithm.is_none()
        && matches!(rf.render_fmt(), OutputFormat::Png | OutputFormat::Jpeg { .. } | OutputFormat::Webp { .. })
        && cogzilla_tiler::metatile::is_metatile_eligible(&plan.style, engine.tiler.accelerated().is_some(), {
            let affine = cog.index.full_res().pixel_to_crs;
            affine.b != 0.0 || affine.d != 0.0
        })
    {
        plan.format = TilerOutputFormat::Raster(OutputFormat::RawRgba);
        let size = treq.tile_size;
        // Preserve repeated parameters and their order. Only the encoder fields are
        // immaterial after resolving an 8-bit visual product.
        let render_params: Vec<_> = raw_query
            .split('&')
            .filter(|pair| {
                !matches!(
                    pair.split_once('=').map(|(name, _)| name),
                    Some("format" | "f" | "quality")
                )
            })
            .collect();
        let reader = Arc::new(cog_reader(engine, cog));
        let ifd_idx = reader.rgba_overview(&geobox, &plan)?;
        let key = cogzilla_tiler::metatile::MetatileCompatKey {
            ifd_idx,
            source_uri: cog.uri.clone(),
            validator_or_gen: cog.id,
            z,
            tms_id: tms.to_owned(),
            tile_size: size,
            render_fingerprint: format!("{render_params:?}/{auto_etag:?}/{:?}", pq.registry_epoch),
        };
        let grey = plan.style.draws_one_grey_band() && plan.custom_colormap.is_none();
        let plan = Arc::new(plan);
        let row_grid = move |row: cogzilla_tiler::metatile::TileRow| -> Result<GeoBox, TilerError> {
            let mut grid = GeoBox::from_tms_tile(tms_def, z, row.first_x, row.y, Some(size))?;
            grid.width *= row.columns;
            Ok(grid)
        };
        let can_merge = {
            let reader = reader.clone();
            let plan = plan.clone();
            move |row| {
                row_grid(row)
                    .and_then(|grid| reader.rgba_overview(&grid, &plan))
                    .is_ok_and(|overview| overview == ifd_idx)
            }
        };
        let engine_for_row = Arc::clone(engine);
        let receipt_for_row = Arc::clone(&leader_receipt);
        let rgba = scheduler
            .render_metatile_rows_if(key, (x, y), can_merge, move |row| {
                let reader = reader.clone();
                let plan = plan.clone();
                let engine = Arc::clone(&engine_for_row);
                let receipt_slot = Arc::clone(&receipt_for_row);
                async move {
                    let grid = row_grid(row)?;
                    let (out, receipt) = reader.render_with_receipt(&grid, &plan).await?;
                    engine.stats.record_receipt(receipt);
                    *receipt_slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(receipt);
                    Ok(out.bytes)
                }
            })
            .await?;
        let encode = if grey {
            cogzilla_tiler::encode_rgba_output
        } else {
            cogzilla_tiler::encode::encode_rgba_output_colour
        };
        let data = encode(
            size as usize,
            size as usize,
            &rgba,
            rf.render_fmt(),
            pq.return_mask,
        );
        return Ok((data, ct, auto_etag));
    }
    let (data, receipt) = render_cogs_with_plan_and_receipt(engine, &cogs, &geobox, &plan).await?;
    *leader_receipt
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(receipt);
    let geotiff_nodata = resolve_geotiff_nodata(&pq, cogs.first().map(Arc::as_ref));
    let data = match vertical {
        Some((datum, kind, elevation)) => {
            let opts = cogzilla_tiler::vertical::ShiftOptions {
                nodata: geotiff_nodata
                    .as_deref()
                    .and_then(|s| s.trim().parse::<f64>().ok()),
                mask_plane: pq.return_mask,
                terrain_nodata: pq.nodata_height.map(f64::from),
            };
            crate::http::vertical::shift_tile(
                engine,
                elevation,
                datum,
                kind,
                data,
                (out_dim, out_dim),
                out_bbox,
                u16::try_from(tms_def.epsg).unwrap_or(0),
                opts,
            )
            .await?
        }
        None => data,
    };
    let (out_bytes, out_ct) = rf.finalize(
        data,
        out_dim,
        out_dim,
        out_bbox,
        u16::try_from(tms_def.epsg).unwrap_or(0),
        pq.jpeg_quality,
        pq.return_mask,
        geotiff_nodata.as_deref(),
    )?;
    let out_bytes =
        cog_array_in_its_type_opened(engine, cog_array, &cogs, rf.render_fmt(), out_ct, out_bytes)
            .await?;
    Ok((out_bytes, out_ct, auto_etag))
}

/// Render the two channels of a `colormap_2d` tile as a masked `.npy` on the CPU path, then
/// paint them through the 2D colormap into a true-colour image.
async fn render_bivariate_rgba(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    geobox: &GeoBox,
    pixels: usize,
    mut plan: RenderPlan,
    pq: &ParsedQuery,
    colormap: cogzilla_tiler::Colormap2dName,
) -> Result<Vec<u8>, TilerError> {
    plan.format = TilerOutputFormat::Raster(OutputFormat::Npy);
    plan.return_mask = true;
    plan.custom_colormap = None;
    let npy = render_cogs_with_plan(engine, cogs, geobox, &plan).await?;
    paint_bivariate(&npy, pixels, pq, colormap)
}

fn paint_bivariate(
    npy: &[u8],
    pixels: usize,
    pq: &ParsedQuery,
    colormap: cogzilla_tiler::Colormap2dName,
) -> Result<Vec<u8>, TilerError> {
    let rescales = cogzilla_tiler::style::resolve::numeric_rescales(&pq.rescale)?;
    let r = |i: usize| {
        rescales
            .get(i)
            .or(rescales.first())
            .copied()
            .unwrap_or((0.0, 255.0))
    };
    let paint = cogzilla_tiler::style::paint::Paint::Bivariate {
        min: [r(0).0, r(1).0],
        max: [r(0).1, r(1).1],
        colormap,
    };
    cogzilla_tiler::style::paint::paint_masked_npy(npy, pixels, &paint)
}

async fn handle_cog_stac(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut opts = CogStacItemOpts {
        id: None,
        collection: None,
        collection_url: None,
        asset_name: None,
        asset_href: None,
        asset_media_type: None,
        asset_roles: Vec::new(),
        extensions: Vec::new(),
        datetime: String::new(),
        with_proj: true,
        with_raster: true,
        with_eo: true,
    };
    for (k, v) in raw_query.split('&').filter_map(|p| p.split_once('=')) {
        let dec = percent_decode(v);
        match query_key(k).as_ref() {
            "id" if !dec.is_empty() => opts.id = Some(dec),
            "collection" if !dec.is_empty() => opts.collection = Some(dec),
            "collection_url" if !dec.is_empty() => opts.collection_url = Some(dec),
            "asset_name" if !dec.is_empty() => opts.asset_name = Some(dec),
            "asset_href" if !dec.is_empty() => opts.asset_href = Some(dec),
            "asset_media_type" if !dec.is_empty() => opts.asset_media_type = Some(dec),
            "asset_roles" => opts.asset_roles.extend(
                dec.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from),
            ),
            "extensions" => opts.extensions.extend(
                dec.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from),
            ),
            "datetime" if !dec.is_empty() => opts.datetime = dec,
            "with_proj" => {
                opts.with_proj = parse_bool_param(v).ok_or_else(|| {
                    TilerError::BadRequest(format!("invalid with_proj={dec}: expected boolean"))
                })?
            }
            "with_raster" => {
                opts.with_raster = parse_bool_param(v).ok_or_else(|| {
                    TilerError::BadRequest(format!("invalid with_raster={dec}: expected boolean"))
                })?
            }
            "with_eo" => {
                opts.with_eo = parse_bool_param(v).ok_or_else(|| {
                    TilerError::BadRequest(format!("invalid with_eo={dec}: expected boolean"))
                })?
            }
            _ => {}
        }
    }
    if opts.datetime.is_empty() {
        opts.datetime = utc_now_rfc3339();
    }
    Ok((
        Bytes::from(
            build_cog_stac_item(&engine.tiler, &cogs[0], &ortho, opts)
                .await?
                .to_string(),
        ),
        "application/geo+json",
    ))
}

async fn handle_cog_map(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    cog_array: Option<ArrayAsked>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), TilerError> {
    let r = prepare_cog_render(engine, pq, None, false).await?;
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(&r.cogs[0], &r.ortho)?.is_some();
    let full = r.cogs[0].index.full_res();
    let resolved_raw = pq
        .bbox_param
        .map(|raw| resolve_input_bbox(raw, pq.bbox_crs.as_ref().map(|(c, _)| c)))
        .transpose()?;
    let (native_crs, native_epsg, native_bounds) =
        dataset_native_crs_and_bounds_with_ortho(engine, &r.cogs[0], &r.ortho).await?;
    let (dst_crs, dst_epsg, used_native_crs, wgs_bbox, out_bbox) = resolve_cog_map_crs_and_bboxes(
        &engine.tiler,
        &r.cogs[0],
        &r.ortho,
        native_crs,
        native_epsg,
        native_bounds,
        pq.dst_crs.clone().or_else(|| pq.bounds_crs.clone()),
        r.render.ct == GEOTIFF_CONTENT_TYPE,
        resolved_raw,
        pq.bbox_crs.as_ref(),
    )
    .await?;
    let (out_w, out_h) = if used_native_crs && !rpc_active {
        let px_x = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d).max(1e-12);
        let px_y = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e).max(1e-12);
        let (nat_w_f, nat_h_f) = (
            (out_bbox[2] - out_bbox[0]).abs() / px_x,
            (out_bbox[3] - out_bbox[1]).abs() / px_y,
        );
        if pq.width.is_some() || pq.height.is_some() {
            resolve_query_dims_f64(nat_w_f, nat_h_f, pq.width, pq.height)
        } else {
            // Scale both sides together, rounding the window once as rio-tiler does.
            cogzilla_tiler::plan::dims::max_size_dims(
                nat_w_f.round_ties_even() as u32,
                nat_h_f.round_ties_even() as u32,
                pq.image_max_size(),
            )
        }
    } else {
        r.resolve_dims(
            engine,
            pq,
            &r.cogs[0],
            (&dst_crs, wgs_bbox, out_bbox),
            pq.image_max_size(),
            None,
        )
    };
    let resample = cogzilla_tiler::plan::dims::resolve_resample_for_crs(
        Some(engine.tiler.as_ref()),
        pq.resample,
        pq.reproject,
        Some(&r.cogs[0]),
        Some(&dst_crs),
        dst_epsg.unwrap_or(0),
    );
    let data = r
        .render_bbox(
            engine,
            pq,
            BboxRenderTarget {
                bbox: out_bbox,
                crs: dst_crs,
                w: out_w,
                h: out_h,
            },
            resample,
        )
        .await?;
    r.finalize_and_retype(
        engine,
        pq,
        data,
        (out_w, out_h, out_bbox, Some(dst_epsg)),
        cog_array,
        geo_meta,
    )
    .await
}

async fn handle_cog_wmts(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    raw_query: &str,
    explicit_tms: Option<&str>,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    if let Some(tms) = explicit_tms {
        lookup_tms_or_404(tms)?;
    }
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let rpc = resolve_cog_rpc_with_terrain(&engine.tiler, &cogs[0], &ortho).await?;
    let bounds = cog_reader(engine, &cogs[0])
        .info_resolved(rpc.clone())?
        .bounds_wgs84;
    let wmts_params = build_wmts_params(
        host,
        "cog",
        "Cloud Optimized GeoTIFF",
        bounds,
        pq,
        pq.tile_format
            .as_deref()
            .unwrap_or(crate::api::representation::PNG.ext),
        raw_query,
    );
    let xml = if let Some(tms) = explicit_tms {
        let (dmin, dmax) = cog_tms_zoom_range_resolved(&engine.tiler, &cogs[0], tms, rpc.as_ref())?;
        let (minz, maxz) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
        build_wmts_capabilities(tms, minz, maxz, &wmts_params)
    } else {
        let mut entries: Vec<(&str, u8, u8)> = Vec::new();
        for t in cogzilla_tiler::ALL_TMS.iter() {
            if let Ok((dmin, dmax)) =
                cog_tms_zoom_range_resolved(&engine.tiler, &cogs[0], t.id, rpc.as_ref())
            {
                let (z0, z1) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
                entries.push((t.id, z0, z1));
            }
        }
        build_wmts_capabilities_multi(&entries, None, &wmts_params)
    };
    Ok((Bytes::from(xml), "application/xml"))
}

async fn handle_cog_point(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    coord: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    let cogs =
        open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(TilerError::BadRequest(
            "expected /cog/point/{lon},{lat}".into(),
        ));
    };
    let json = cog_point_json(engine, pq, cogs, (x, y), pq.coord_crs.as_ref()).await?;
    json_payload_ok(json)
}

/// The body of `/cog/point` for the point `(x, y)` of `coord_crs` (longitude and latitude when
/// `None`) in the datasets of the query. WMS `GetFeatureInfo` answers from it too.
pub(super) async fn cog_point_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    cogs: Vec<Arc<cogzilla_tiler::OpenedCog>>,
    (x, y): (f64, f64),
    coord_crs: Option<&cogzilla_tiler::CrsModel>,
) -> Result<serde_json::Value, TilerError> {
    let (lon, lat) = coord_to_lonlat(x, y, coord_crs)?;
    let opts = PointOpts {
        unscale: pq.unscale,
        nodata_override: effective_nodata_override(&cogs, pq.nodata),
        ortho: pq.ortho_options(),
    };
    let elevation = match pq.vertical_datum {
        Some(_) => Some(crate::http::vertical::elevation_band(pq, &cogs)?),
        None => None,
    };
    let data_bands = default_bands(&cogs);
    let single = (cogs.len() == 1).then(|| Arc::clone(&cogs[0]));
    let stacked = stacked_band_descriptions(&cogs);
    let mut pt = if cogs.len() == 1 {
        // `bidx` and `expression` name source bands, alpha included.
        let bands = PointBands::for_request(pq.expr_raw.is_some() || !pq.bidx.is_empty());
        cog_reader(engine, &cogs[0])
            .point_bands(lon, lat, bands, &opts)
            .await?
    } else {
        MultiCogReader::new(Arc::clone(&engine.tiler), cogs)
            .point(lon, lat, &opts)
            .await?
    };
    if let (Some(datum), Some(elevation)) = (pq.vertical_datum, elevation) {
        pt.exact_values.clear();
        crate::http::vertical::shift_point(engine, elevation, datum, (lon, lat), &mut pt.values)
            .await?;
    }
    let descriptions = match &single {
        Some(cog) => cog_band_descriptions_for_names(cog, &pt.band_names),
        None => stacked,
    };
    let mut json = crate::http::request_helpers::point_result_json(
        if coord_crs.is_some() {
            [x, y]
        } else {
            pt.coordinates
        },
        pt.json_values(),
        &pt.band_names,
        &descriptions,
    );
    apply_source_point_filters(&mut json, pq.expr_raw.as_deref(), &pq.bidx, data_bands)?;
    Ok(json)
}

async fn handle_cog_preview(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_array: Option<ArrayAsked>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), TilerError> {
    let auto_fmt = explicit_dims.is_none() && FormatRequest::is_auto_request(ext_opt, pq);
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let full = grid_cog.index.full_res();
    let is_georef = grid_cog.index.is_georeferenced();
    if !is_georef && pq.dst_crs.is_some() {
        let _ = engine.get_or_build_crs(grid_cog)?;
    }
    let rpc_active = cogzilla_tiler::ortho::resolve_cog_rpc(grid_cog, &r.ortho)?.is_some();
    let (crs_opt, bbox, native) = if is_georef {
        let crs = engine.get_or_build_crs(grid_cog)?;
        let rpc = resolve_cog_rpc_with_terrain(&engine.tiler, grid_cog, &r.ortho).await?;
        let (bbox, native) = cog_extents(engine, grid_cog, rpc)?;
        (Some(crs), bbox, native)
    } else {
        (
            None,
            [0.0, 0.0, full.width as f64, full.height as f64],
            None,
        )
    };
    let (data, out_bbox, out_w, out_h, out_epsg) = if let Some((ref dst_crs, dst_epsg)) = pq.dst_crs
    {
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        let dst_bbox =
            crate::api::parsing::project_bounds_to_crs(bbox, native_ref, dst_crs, dst_epsg)?;
        let (out_w, out_h) = r.resolve_dims(
            engine,
            pq,
            grid_cog,
            (dst_crs, bbox, dst_bbox),
            pq.image_max_size(),
            explicit_dims,
        );
        let rs = resolve_resample(Some(engine), pq, Some(grid_cog), dst_epsg);
        let d = r
            .render_bbox(
                engine,
                pq,
                BboxRenderTarget {
                    bbox: dst_bbox,
                    crs: dst_crs.clone(),
                    w: out_w,
                    h: out_h,
                },
                rs,
            )
            .await?;
        (d, dst_bbox, out_w, out_h, dst_epsg)
    } else {
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            cogzilla_tiler::plan::dims::preview_dims(
                full.width,
                full.height,
                pq.image_max_size(),
                pq.width,
                pq.height,
            )
        });
        let (nat_epsg, nat_bbox) = cog_native_epsg_and_bounds(grid_cog);
        let north_up = full.pixel_to_crs.is_axis_aligned()
            && full.pixel_to_crs.a > 0.0
            && full.pixel_to_crs.e < 0.0;
        if !is_georef && r.render.ct == GEOTIFF_CONTENT_TYPE {
            return Err(TilerError::BadRequest(
                "GeoTIFF output requires a georeferenced dataset; use .png, .jpg, .webp, or .npy"
                    .into(),
            ));
        }
        if pq.registered_algorithm.is_some()
            || (is_georef
                && ((r.render.ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active))
                    || (rpc_active && r.ortho.is_explicitly_requested())))
        {
            let rs = if is_georef {
                resolve_resample(Some(engine), pq, Some(grid_cog), 4326)
            } else {
                pq.resample
            };
            let d = r
                .render_bbox(
                    engine,
                    pq,
                    BboxRenderTarget {
                        bbox,
                        crs: cogzilla_tiler::CrsModel::WGS84,
                        w: out_w,
                        h: out_h,
                    },
                    rs,
                )
                .await?;
            (d, bbox, out_w, out_h, 4326)
        } else if is_georef && r.render.ct == GEOTIFF_CONTENT_TYPE && !north_up {
            let crs = crs_opt.ok_or_else(|| {
                TilerError::Io(cogzilla_tiler::IoError::Fs(std::io::Error::other(
                    "expected CRS for georeferenced GeoTIFF render",
                )))
            })?;
            let d = r
                .render_bbox(
                    engine,
                    pq,
                    BboxRenderTarget {
                        bbox: nat_bbox,
                        crs,
                        w: out_w,
                        h: out_h,
                    },
                    pq.resample,
                )
                .await?;
            (d, nat_bbox, out_w, out_h, nat_epsg.unwrap_or(4326))
        } else {
            let mut preview_style = r.render.style.clone();
            if pq.unscale && !preview_style.needs_source_unscale(r.read_format(pq)) {
                apply_unscale_cogs(&mut preview_style, &r.cogs, None);
            }
            let d = cogzilla_tiler::bbox::render_bbox_with_request(
                &engine.tiler,
                &r.cogs,
                &cogzilla_tiler::bbox::BboxRenderRequest::new(
                    bbox,
                    out_w,
                    out_h,
                    &preview_style,
                    r.read_format(pq),
                )
                .native_preview()
                .resample(pq.resample)
                .nodata(effective_nodata_override(&r.cogs, pq.nodata))
                .styling(r.render.custom_lut.as_ref(), r.render.cf.as_ref())
                .return_mask(pq.return_mask || pq.colormap_2d.is_some())
                .unscale(pq.unscale),
            )
            .await?;
            let (out_bbox, out_epsg) = if is_georef {
                (nat_bbox, nat_epsg.unwrap_or(4326))
            } else {
                (bbox, 4326)
            };
            (d, out_bbox, out_w, out_h, out_epsg)
        }
    };
    r.finalize_and_retype(
        engine,
        pq,
        data,
        (out_w, out_h, out_bbox, is_georef.then_some(Some(out_epsg))),
        cog_array,
        geo_meta,
    )
    .await
}

async fn handle_cog_bbox(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    raw_bbox: [f64; 4],
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_array: Option<ArrayAsked>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), TilerError> {
    let bbox = resolve_input_bbox(raw_bbox, pq.coord_crs.as_ref())?;
    let auto_fmt = explicit_dims.is_none() && FormatRequest::is_auto_request(ext_opt, pq);
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let wgs_bbox = bbox_to_wgs84(bbox, pq.coord_crs.as_ref())?;
    let bbox_max = effective_bbox_max_size(pq);
    let (dst_crs, out_bbox, epsg) =
        cogzilla_tiler::stac::server_render::select_bbox_target_with_coord_crs(
            bbox,
            wgs_bbox,
            pq.coord_crs.as_ref(),
            resolve_bbox_dst_crs(pq),
            pq.dst_crs.clone(),
            pq.coord_crs_epsg,
            pq.coord_crs_3857,
        )?;
    let (out_w, out_h) = r.resolve_dims(
        engine,
        pq,
        grid_cog,
        (&dst_crs, wgs_bbox, out_bbox),
        bbox_max,
        explicit_dims,
    );
    let rs = resolve_resample(Some(engine), pq, Some(grid_cog), epsg);
    let data = r
        .render_bbox(
            engine,
            pq,
            BboxRenderTarget {
                bbox: out_bbox,
                crs: dst_crs,
                w: out_w,
                h: out_h,
            },
            rs,
        )
        .await?;
    r.finalize_and_retype(
        engine,
        pq,
        data,
        (out_w, out_h, out_bbox, Some(Some(epsg))),
        cog_array,
        geo_meta,
    )
    .await
}

async fn handle_cog_feature<B>(
    engine: &Arc<TileEngine>,
    pq: &mut ParsedQuery,
    req: Request<B>,
    ext_opt: Option<&str>,
    explicit_dims: Option<(u32, u32)>,
    cog_array: Option<ArrayAsked>,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let auto_fmt = explicit_dims.is_none() && FormatRequest::is_auto_request(ext_opt, pq);
    let (mask, bbox) = read_feature_polygon_mask(req.into_body(), pq.coord_crs.as_ref()).await?;
    let r = prepare_cog_render(engine, pq, ext_opt, auto_fmt).await?;
    let grid_cog = target_grid_cog(&r.cogs, &r.render.style);
    let (dst_crs, out_bbox, out_epsg) = resolve_feature_target(pq, &mask)?;
    let resample = resolve_resample(Some(engine), pq, Some(grid_cog), out_epsg);
    let (out_w, out_h) = r.resolve_dims(
        engine,
        pq,
        grid_cog,
        (&dst_crs, bbox, out_bbox),
        effective_bbox_max_size(pq),
        explicit_dims,
    );
    let eff_nodata = effective_nodata_override(&r.cogs, pq.nodata);
    let data = if pq.shape_mask && pq.registered_algorithm.is_some() {
        let geobox = GeoBox::from_bbox(out_bbox, dst_crs, out_w, out_h)?;
        let mut plan = r
            .render
            .to_render_plan(pq, resample, eff_nodata, r.ortho.clone());
        plan.format = TilerOutputFormat::Raster(r.read_format(pq));
        plan.return_mask |= pq.colormap_2d.is_some();
        let out = if r.cogs.len() == 1 {
            let reader = cogzilla_tiler::CogReader::from_opened(
                Arc::clone(&engine.tiler),
                Arc::clone(&r.cogs[0]),
            );
            cogzilla_tiler::render_via_read_with_poly_mask(&reader, &geobox, &plan, Some(&mask))
                .await?
        } else {
            let reader =
                cogzilla_tiler::MultiCogReader::new(Arc::clone(&engine.tiler), r.cogs.clone());
            cogzilla_tiler::render_via_read_with_poly_mask(&reader, &geobox, &plan, Some(&mask))
                .await?
        };
        out.bytes
    } else if pq.shape_mask {
        let mut mask_style = r.render.style.clone();
        if pq.unscale && !mask_style.needs_source_unscale(r.read_format(pq)) {
            apply_unscale_cogs(&mut mask_style, &r.cogs, None);
        }
        cogzilla_tiler::bbox::render_bbox_with_request(
            &engine.tiler,
            &r.cogs,
            &cogzilla_tiler::bbox::BboxRenderRequest::new(
                out_bbox,
                out_w,
                out_h,
                &mask_style,
                r.read_format(pq),
            )
            .dst_crs(&dst_crs)
            .poly_mask(Some(&mask))
            .resample(resample)
            .nodata(eff_nodata)
            .styling(r.render.custom_lut.as_ref(), r.render.cf.as_ref())
            .return_mask(pq.return_mask || pq.colormap_2d.is_some())
            .unscale(pq.unscale)
            .ortho(&r.ortho),
        )
        .await?
    } else {
        r.render_bbox(
            engine,
            pq,
            BboxRenderTarget {
                bbox: out_bbox,
                crs: dst_crs,
                w: out_w,
                h: out_h,
            },
            resample,
        )
        .await?
    };
    r.finalize_and_retype(
        engine,
        pq,
        data,
        (out_w, out_h, out_bbox, Some(Some(out_epsg))),
        cog_array,
        geo_meta,
    )
    .await
}

fn build_dem_bands(
    pq: &ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
) -> Result<RenderStyle, TilerError> {
    let full = cogs[0].index.full_res();
    let mut style = build_render_style(pq, default_bands(cogs), full.sample_type)?;
    if pq.unscale {
        apply_unscale_cogs(&mut style, cogs, None);
    }
    style.ensure_raster()?;
    Ok(style)
}

async fn prepare_cog_stats_inputs(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
) -> Result<(Vec<Arc<cogzilla_tiler::OpenedCog>>, DefaultBands, bool), TilerError> {
    let cogs =
        open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let db = default_bands(&cogs);
    let (_, is_dem_alg) =
        cogzilla_tiler::stac::server_helpers::check_stats_algorithm(pq.algorithm.as_deref(), true)?;
    Ok((cogs, db, is_dem_alg))
}

async fn compute_whole_cog_statistics_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let (cogs, db, is_dem_alg) = prepare_cog_stats_inputs(engine, pq).await?;
    let full = cogs[0].index.full_res();
    let ortho = pq.ortho_options();
    let json = if is_dem_alg {
        let bbox = cog_bounds(engine, &cogs[0], &ortho).await?;
        let (out_w, out_h) = cogzilla_tiler::plan::dims::preview_dims(
            full.width,
            full.height,
            pq.image_max_size(),
            pq.width,
            pq.height,
        );
        let bands = build_dem_bands(pq, &cogs)?;
        let stats_opts = build_stats_options(pq, false)?;
        compute_cog_whole_dem_stats(
            &engine.tiler,
            &cogs,
            bbox,
            out_w,
            out_h,
            &bands,
            pq.resample,
            effective_nodata_override(&cogs, pq.nodata),
            pq.unscale,
            pq.algorithm.as_deref().unwrap_or("algorithm"),
            &stats_opts,
            &ortho,
        )
        .await?
    } else {
        let stats_opts = build_stats_options_with_bands(pq, true, db, Some(reads_type(&cogs)))?;
        compute_cog_stack_statistics(
            &engine.tiler,
            &cogs,
            pq.max_size.to_raw(),
            None,
            pq.unscale,
            effective_nodata_override(&cogs, pq.nodata),
            &stats_opts,
            &ortho,
        )
        .await?
    };
    json_payload_ok(json)
}

async fn handle_cog_statistics<B>(
    engine: &Arc<TileEngine>,
    method: &Method,
    pq: ParsedQuery,
    req: Request<B>,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Resp, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (ndjson, body_bytes) =
        super::statistics::prepare_statistics_request(method, &pq, req).await?;

    // Whole-dataset GET /cog/statistics: route through singleflight + generation-keyed cache
    // with ETag opt-in, while keeping POST bodies, zones_url, streamed NDJSON, and errors uncached.
    if *method == Method::GET && pq.zones_url.is_none() {
        ensure_sources_fresh_for_cache(engine, &pq.urls, pq.dem_url.as_deref())
            .await
            .map_err(TilerError::Io)?;
        let generation = engine
            .store
            .invalidation_epoch
            .load(std::sync::atomic::Ordering::Acquire);
        let cache_key = format!("GET:{path}?{raw_query}#repr=application/json#gen={generation}");
        let cached = engine
            .tile_cache
            .get_or_render_with_forced_etag(cache_key, || {
                compute_whole_cog_statistics_json(engine, &pq)
            })
            .await;
        return Ok(to_http_response_cached(engine, cached, if_none_match));
    }

    // `dst_crs` only takes effect on a masked grid, so with it an empty body means the
    // dataset's full footprint posted as a Feature.
    let whole_body = body_bytes.is_empty() && pq.zones_url.is_none();
    if whole_body && pq.dst_crs.is_none() {
        let (bytes, ct) = compute_whole_cog_statistics_json(engine, &pq).await?;
        return Ok(plain_resp(StatusCode::OK, bytes, ct));
    }

    let (cogs, db, is_dem_alg) = prepare_cog_stats_inputs(engine, &pq).await?;
    let ortho = pq.ortho_options();
    let stats_opts = if is_dem_alg {
        build_stats_options(&pq, false)?
    } else {
        build_stats_options_with_bands(&pq, true, db, Some(reads_type(&cogs)))?
    };
    // Prune the zone stream only when we know the extent of every source.
    let mut ds_bounds: Option<[f64; 4]> = None;
    if pq.zones_url.is_some() {
        for cog in &cogs {
            let Ok(b) = cog_bounds(engine, cog, &ortho).await else {
                ds_bounds = None;
                break;
            };
            ds_bounds = Some(ds_bounds.map_or(b, |a| {
                [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ]
            }));
        }
    }
    let cogs_for_bounds = Arc::clone(&cogs[0]);
    let (eng_c, cogs_c, pq_c, ortho_c) = (Arc::clone(engine), cogs, Arc::new(pq.clone()), ortho);
    let compute_for_mask = Arc::new(
        move |mask: Arc<crate::stats::PolygonMask>, bbox: [f64; 4]| {
            let (eng, cogs_i, opts_i, pq_i, ortho_i) = (
                Arc::clone(&eng_c),
                cogs_c.clone(),
                stats_opts.clone(),
                Arc::clone(&pq_c),
                ortho_c.clone(),
            );
            async move {
                if is_dem_alg {
                    let alg_name = pq_i.algorithm.as_deref().unwrap_or("algorithm");
                    if mask.is_empty() {
                        return Ok((
                            serde_json::json!({ "b1": compute_f32_band_stats(&[], alg_name, &opts_i) }),
                            Vec::new(),
                        ));
                    }
                    let wgs = cogzilla_tiler::CrsModel::WGS84;
                    let dst = opts_i.dst_crs.as_ref().unwrap_or(&wgs);
                    let wgs_bbox = bbox;
                    let bbox = cogzilla_tiler::statistics::polygon_grid_bbox(&mask, wgs_bbox, dst)?;
                    let (out_w, out_h) = if pq_i.max_size == cogzilla_tiler::MaxSize::Native {
                        cogzilla_tiler::plan::dims::resolve_bbox_query_dims_with_ortho(
                            &eng.tiler,
                            &cogs_i[0],
                            dst,
                            wgs_bbox,
                            bbox,
                            0,
                            pq_i.width,
                            pq_i.height,
                            &ortho_i,
                        )
                    } else {
                        cogzilla_tiler::plan::dims::bbox_aspect_dims(
                            bbox,
                            pq_i.image_max_size(),
                            pq_i.width,
                            pq_i.height,
                        )
                    };
                    let bands = build_dem_bands(&pq_i, &cogs_i)?;
                    let stat = render_bbox_stats_in_crs(
                        &eng.tiler,
                        &cogs_i,
                        &BboxStatsRequest {
                            bbox,
                            width: out_w,
                            height: out_h,
                            poly_mask: Some(&mask),
                            style: &bands,
                            resample: pq_i.resample,
                            nodata_override: effective_nodata_override(&cogs_i, pq_i.nodata),
                            unscale: pq_i.unscale,
                            description: alg_name,
                            stats_opts: &opts_i,
                            ortho: &ortho_i,
                        },
                        dst,
                    )
                    .await?;
                    return Ok((serde_json::json!({ "b1": stat }), Vec::new()));
                }
                let stats = compute_cog_stack_statistics(
                    &eng.tiler,
                    &cogs_i,
                    pq_i.max_size.to_raw(),
                    Some(&mask),
                    pq_i.unscale,
                    effective_nodata_override(&cogs_i, pq_i.nodata),
                    &opts_i,
                    &ortho_i,
                )
                .await?;
                Ok((stats, Vec::new()))
            }
        },
    );
    if whole_body {
        let bounds = cog_bounds(engine, &cogs_for_bounds, &pq.ortho_options()).await?;
        let (_, geometry) = cogzilla_tiler::wgs84_bbox_geometry(bounds);
        let feature = serde_json::json!({ "type": "Feature", "geometry": geometry });
        let (mask, bbox) = super::request_helpers::parse_feature_mask_or_null(&feature, None)?;
        let (stats, _) = compute_for_mask(Arc::new(mask), bbox).await?;
        let (bytes, ct) = json_payload_ok(stats)?;
        return Ok(plain_resp(StatusCode::OK, bytes, ct));
    }
    super::statistics::dispatch_zones_or_geojson_stats(
        engine,
        &pq,
        &body_bytes,
        pq.coord_crs.as_ref(),
        ds_bounds,
        ndjson,
        false,
        None,
        compute_for_mask,
    )
    .await
}

mod terrain;

#[cfg(test)]
mod bounds_crs_tests;

#[cfg(test)]
mod cog_unit_tests;
#[cfg(test)]
mod dem_gcp_metadata_tests;
