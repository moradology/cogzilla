
use cogzilla_tiler::deps::kernel::{OutputFormat, ResampleMode};
use cogzilla_tiler::deps::kernel::pixel_selection::{Selected, Selection};
use cogzilla_pgstac::PgStac;
use crate::pgstac_http::query_params::query_value;
use cogzilla_tiler::deps::proj::{TileCoord, tile_bounds_3857};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::pgstac_ops::{CrsMosaicParams, MosaicColormap, PartSize, PlanesTile, WebMercatorTileCallbacks, WebMercatorTileParams, render_web_mercator_mosaic_tile};
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::http::Resp;
use crate::http::array_type::ArrayRule;
use crate::http::ogc::{TileRequestParams, build_tile_request};
use crate::http::paint::Paint;
use crate::http::parsing::parse_ext_format;
use crate::http::pgstac::{Ctx, MosaicSource, PixelItemsQuery, db_error, detail, engine_error, no_content, pixel_items, placed, placed_as, resolve_planes_kind, source_identity};
use crate::http::pgstac::part::{PartImageSpec, part_image_of, run_crs_mosaic};
use crate::http::pgstac::search::{collect_scenes, tile_polygon, tms_tile_polygon};
use crate::http::pgstac::validation::{TmsTileAddr, check_mosaic_query, expression_names, normalized_index_as_band_math, planes_read_all, renderer_assets, tile_grid, wants_planes};
use crate::http::query::ParsedQuery;
use crate::http::responses::to_http_response_cached;
use crate::tile_cache::{CachedTile, SourceValidator};
use bytes::Bytes;
use hyper::StatusCode;
use std::future::Future;
use std::sync::Arc;

/// Validate request-derived `@scale` (`1..=8`) and compute the tile side in pixels without
/// overflow or wraparound, enforcing `max_ts` (`COGZILLA_MAX_TILESIZE`).
pub(super) fn checked_tile_side_with_max(
    scale: Option<u32>,
    default_tile_size: u32,
    max_ts: u32,
) -> Result<u32, Resp> {
    let side = match scale {
        None => default_tile_size,
        Some(s) if (1..=8).contains(&s) => s
            .checked_mul(256)
            .ok_or_else(|| detail(StatusCode::BAD_REQUEST, "a tile's scale is from @1x to @8x"))?,
        Some(_) => return Err(detail(StatusCode::BAD_REQUEST, "a tile's scale is from @1x to @8x")),
    };
    if side == 0 || side > max_ts {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            format!("tile size {side} exceeds maximum {max_ts}"),
        ));
    }
    Ok(side)
}

/// Validate request-derived `@scale` (`1..=8`) and compute the tile side in pixels, enforcing
/// `Config::global().max_tilesize`.
pub(super) fn checked_tile_side(scale: Option<u32>, default_tile_size: u32) -> Result<u32, Resp> {
    checked_tile_side_with_max(scale, default_tile_size, crate::config::Config::global().max_tilesize)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PgTileReq<'a> {
    pub(super) source: MosaicSource<'a>,
    pub(super) scale: Option<u32>,
    pub(super) ext: &'a str,
}

fn tile_output_dtype(source: MosaicSource<'_>, pq: &ParsedQuery, ext: &str) -> Result<Option<SampleType>, EngineError> {
    use crate::http::mosaic_render::{registered_output_dtype, resolve_output_dtype};
    let default = registered_output_dtype(source.record().metadata.pointer("/cogzilla/output_dtype"))?;
    resolve_output_dtype(pq, Some(ext), default)
}

pub(super) async fn render_non_mercator_tms_tile(
    ctx: &Ctx<'_>, pg: &PgStac, tms_def: &'static cogzilla_tiler::deps::tms::TmsDef,
    addr: TmsTileAddr, req: &PgTileReq<'_>, mut pq: ParsedQuery, pairs: &[(String, String)],
) -> Resp {
    let PgTileReq { source, scale, ext } = *req;
    let res: Result<Resp, Resp> = async {
        let output_dtype = tile_output_dtype(source, &pq, ext).map_err(|e| engine_error(&e))?;
        let side = checked_tile_side(scale, pq.tile_size)?;
        if (pq.buffer * 2.0).fract() != 0.0 { return Err(detail(StatusCode::BAD_REQUEST, "`buffer` must be a multiple of `0.5`")); }
        let grown = (side as f32 + 2.0 * pq.buffer).round() as u32;
        let Some(bbox) = tms_def.tile_bounds_for_matrix(addr.matrix, addr.x, addr.y, pq.buffer, side) else { return Ok(no_content()); };
        let Some(under) = tms_tile_polygon(tms_def, addr) else { return Ok(no_content()); };
        if tms_def.epsg == 4326 {
            (pq.buffer, pq.coord_crs_3857, pq.coord_crs, pq.coord_crs_epsg) = (0.0, false, None, None);
            const OF_A_BOX: [&str; 6] = ["buffer", "coord_crs", "dst_crs", "width", "height", "max_size"];
            let filtered: Vec<_> = pairs.iter().filter(|(k, _)| !OF_A_BOX.contains(&k.as_str())).cloned().collect();
            let resp = Box::pin(part_image_of(ctx, pg, &PartImageSpec { source, geometry: &under, searched: Some(&under), bbox, mask: None, size: PartSize::Exact(grown, grown), ext: (!ext.is_empty()).then_some(ext) }, pq, &filtered, output_dtype)).await;
            return Ok(placed_as(resp, bbox, 4326, Some(if tms_def.id == "WorldCRS84Quad" { "crs84" } else { "epsg:4326" })));
        }
        let dst_crs = tms_def.crs_model().map_err(|e| engine_error(&e.into()))?;
        let ext_opt = (!ext.is_empty()).then_some(ext);
        let _index = normalized_index_as_band_math(&mut pq, ext_opt);
        let query = check_mosaic_query(&pq, pairs)?;
        let custom_lut = pq.custom_colormap_json.as_deref()
            .map(|j| cogzilla_tiler::deps::kernel::CustomColormap::parse_opt(j, !pq.rescale.is_empty(), pq.colormap_type_linear))
            .transpose().map_err(|e| detail(StatusCode::BAD_REQUEST, e))?
            .flatten();
        let has_expr = pq.expr_raw.is_some();
        let names = renderer_assets(&mut pq, &query)?;
        let explicit = ext_opt.map(str::to_string).or_else(|| pq.format_param.clone());
        let tiff = matches!(explicit.as_deref(), Some("tif" | "tiff"));
        let format = explicit.as_deref().map(|e| parse_ext_format(e, pq.webp_quality, pq.jpeg_quality)).transpose().map_err(|e| engine_error(&e))?;
        if matches!(format, Some((OutputFormat::RawF32, _))) {
            return Err(detail(StatusCode::BAD_REQUEST, "bare arrays are not written on non-WebMercator pgSTAC tiles; ask for `.npy` or `.tif`"));
        }
        let items = pixel_items(ctx, pg, &PixelItemsQuery { geometry: &under, source, limits: query.limits, names: &names, grid: None, lookup: query.lookup }).await.map_err(|e| db_error(&e))?;
        if items.is_empty() { return Ok(no_content()); }
        let scenes = collect_scenes(&items, &names)?;
        let dim = grown as usize;
        let params = CrsMosaicParams {
            scenes: &scenes, bbox, dst_crs: &dst_crs, dst_epsg: tms_def.epsg, fixed_dims: Some((dim, dim)),
            size: PartSize::Exact(grown, grown), mask: None, asset_as_band: query.asset_as_band,
            resampling: query.resampling, reproject: query.reproject, selection: query.selection,
            quality_expr: query.quality_expr.as_deref(), nodata: pq.nodata, unscale: pq.unscale,
            colormap_explicit: pq.colormap_explicit, custom_lut: custom_lut.as_ref(),
            color_formula: pq.color_formula.as_deref(), has_rescale: !pq.rescale.is_empty(),
            want_array: matches!(format, Some((OutputFormat::Npy, _))), tiff, has_expr,
            has_algorithm: pq.algorithm.is_some(),
            format, explicit_jpg: explicit.as_deref() == Some("jpg"), jpeg_quality: pq.jpeg_quality,
            return_mask: pq.return_mask, geotiff_opts: pq.geotiff_write_options(), tiff_raw_values: true,
        };
        let made = run_crs_mosaic(ctx.engine, &params, &pq, query.selection, pq.expr_raw.as_deref(), output_dtype).await.map_err(|e| engine_error(&e))?;
        Ok(placed(crate::http::responses::to_http_response(ctx.engine, Ok(made), ctx.if_none_match), bbox, tms_def.epsg))
    }.await;
    match res { Ok(r) | Err(r) => r }
}

async fn cached_first_tile<F, Fut>(
    engine: &TileEngine,
    key: String,
    render: F,
) -> Result<CachedTile, EngineError>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<(Bytes, &'static str), EngineError>>,
{
    engine.sync_tile_cache_epoch();
    let validate: &SourceValidator<'_> = &|sources| Box::pin(async move {
        let fresh = engine.store.revalidate_cog_sources(&sources).await;
        engine.sync_tile_cache_epoch();
        fresh
    });
    engine.tile_cache.get_or_render_with_sources(key, validate, || async {
        let (result, sources) = engine.store.capture_cog_reads(render()).await;
        engine.sync_tile_cache_epoch();
        let (bytes, content_type) = result?;
        let sources = sources.filter(|sources| engine.store.cog_sources_are_current(sources));
        Ok((bytes, content_type, sources))
    }).await
}

pub(super) async fn tile(
    ctx: &Ctx<'_>, pg: &PgStac, tile: TileCoord, req: &PgTileReq<'_>,
    mut pq: ParsedQuery, pairs: &[(String, String)],
) -> Resp {
    let PgTileReq { source, scale, ext } = *req;
    let res: Result<Resp, Resp> = async {
        let output_dtype = tile_output_dtype(source, &pq, ext).map_err(|e| engine_error(&e))?;
        let side = checked_tile_side(scale, pq.tile_size)?;
        let odd_for_renderer = !matches!(side, 256 | 512)
            && (pq.algorithm.is_some() || check_mosaic_query(&pq, pairs).is_ok_and(|q| !planes_read_all(&pq, &q)));
        if pq.buffer > 0.0 || odd_for_renderer {
            let buffer = pq.buffer;
            pq.buffer = 0.0;
            let raw = matches!(ext, "bin" | "raw" | "f32") || matches!(query_value(pairs, "format"), Some("bin" | "raw" | "f32"));
            check_mosaic_query(&pq, pairs)?;
            if raw { return Err(detail(StatusCode::BAD_REQUEST, "a tile with a `buffer`, or of a size other than 256 and 512 drawn by the renderer, is drawn as a picture, `.npy` or `.tif`")); }
            if (buffer * 2.0).fract() != 0.0 { return Err(detail(StatusCode::BAD_REQUEST, "`buffer` must be a multiple of `0.5`")); }
            let grown = (side as f32 + 2.0 * buffer).round() as u32;
            let bbox = crate::http::request_helpers::web_mercator_buffered_3857_bbox(tile.z, tile.x, tile.y, buffer, side);
            pq.coord_crs_3857 = true;
            const OF_A_BOX: [&str; 6] = ["buffer", "coord_crs", "dst_crs", "width", "height", "max_size"];
            let filtered: Vec<_> = pairs.iter().filter(|(k, _)| !OF_A_BOX.contains(&k.as_str())).cloned().collect();
            let under = tile_polygon(tile);
            return Ok(Box::pin(part_image_of(ctx, pg, &PartImageSpec { source, geometry: &under, searched: Some(&under), bbox, mask: None, size: PartSize::Exact(grown, grown), ext: (!ext.is_empty()).then_some(ext) }, pq, &filtered, output_dtype)).await);
        }
        let index = normalized_index_as_band_math(&mut pq, Some(ext).filter(|e| !e.is_empty()));
        let query = check_mosaic_query(&pq, pairs)?;
        let custom = pq.custom_colormap_json.as_deref().map(MosaicColormap::parse).transpose().map_err(|e| engine_error(&e))?.flatten();
        let nodata = pq.nodata;
        let planes_wanted = wants_planes(&pq, &query) || custom.is_some() || nodata.is_some();
        let planes_can = planes_read_all(&pq, &query) && pq.algorithm.is_none();
        let planes_preferred = planes_can && query.resampling == ResampleMode::Nearest && query.reproject == ResampleMode::Nearest;
        let expression = pq.expr_raw.clone();
        let names = if planes_wanted { expression_names(&pq, &query)? } else { renderer_assets(&mut pq, &query)? };
        let grid = if pq.nodata.is_some() { None } else { tile_grid(scale, &pq) };
        let tile_geom = tile_polygon(tile);
        let items = pixel_items(ctx, pg, &PixelItemsQuery { geometry: &tile_geom, source, limits: query.limits, names: &names, grid, lookup: query.lookup }).await.map_err(|e| db_error(&e))?;
        if items.is_empty() { return Ok(no_content()); }
        let scenes = collect_scenes(&items, &names)?;

        let explicit = (!ext.is_empty()).then_some(ext).or(pq.format_param.as_deref());
        let tiff = matches!(explicit, Some("tif" | "tiff"));
        let explicit = if tiff { Some("npy") } else { explicit };
        let engine = ctx.engine;
        let dim = side;
        let warm_cache = engine.tile_cache.max_bytes() > 0;
        let validate_read_sources = warm_cache
            && query.selection.is_none_or(|method| method == Selection::First)
            && pq.dem_url.is_none();
        if warm_cache && !validate_read_sources {
            let scene_uris: Vec<String> = scenes.iter().flat_map(|s| s.iter().cloned()).collect();
            let _ = crate::http::request_helpers::ensure_sources_fresh_for_cache(engine, &scene_uris, pq.dem_url.as_deref()).await;
        }
        let scene_id = source_identity(&scenes);
        let cache_key = match output_dtype {
            Some(dtype) => format!("{}?{}#{scene_id:x}|output_dtype={}", ctx.path, ctx.raw_query, dtype.numpy_name()),
            None => format!("{}?{}#{scene_id:x}", ctx.path, ctx.raw_query),
        };
        let render = || async {
            let pq_ref: &ParsedQuery = &pq;
            let params = WebMercatorTileParams {
                output_dtype,
                scenes: &scenes, specs: &query.assets, tile, dim, explicit: explicit.unwrap_or_default(), tiff, auto_format: explicit.is_none(),
                resampling: query.resampling, reproject: query.reproject, asset_as_band: query.asset_as_band,
                selection: query.selection, quality_expr: query.quality_expr.as_deref(), expression: expression.as_deref(),
                has_algorithm: pq.algorithm.is_some(), nodata, unscale: pq.unscale, return_mask: pq.return_mask,
                jpeg_quality: pq.jpeg_quality, colormap: pq.colormap, colormap_explicit: pq.colormap_explicit,
                custom: custom.as_ref(), color_formula: pq.color_formula.as_deref(), has_rescale: !pq.rescale.is_empty(),
                planes_wanted, planes_can, planes_preferred, index, geotiff_opts: pq.geotiff_write_options(),
            };
            let cb = WebMercatorTileCallbacks {
                parse_format: |e: &str| parse_ext_format(e, pq.webp_quality, pq.jpeg_quality),
                numeric_rescales: || pq.numeric_rescales(),
                first_numeric_rescale: || pq_ref.first_numeric_rescale(),
                build_tile_request: |default_bands, st, first: &Arc<cogzilla_tiler::deps::io::OpenedCog>| {
                    let (treq, ct) = build_tile_request(Some(engine), pq_ref, &TileRequestParams { tile, scale_opt: scale, ext_opt: explicit, default_bands, sample_type: st }, false, Some(first))?;
                    let bands = crate::http::band_request::build_band_request_from_style(&treq.style)?;
                    Ok((crate::engine::TileRequest { tile: treq.tile, tile_size: treq.tile_size, bands, resample: treq.resample, format: treq.format, unscale: treq.unscale }, ct))
                },
                has_embedded_palette: |first: &cogzilla_tiler::deps::io::OpenedCog, bands: &BandRequest| crate::http::request_helpers::has_embedded_palette(pq_ref, first, &RenderStyle::from(bands)),
                reads_whole_numbers: |bands: &BandRequest, st| crate::http::parsing::reads_whole_numbers(pq_ref.unscale, &RenderStyle::from(bands), st),
                paint_selected: |bands: &BandRequest, sel: &Selected, pixels| Paint::of(&RenderStyle::from(bands)).map(|p| p.rgba(sel, pixels)),
                wrap_geotiff: |made, ct, fmt, d, lies| crate::http::format::wrap_geotiff_fmt(made, ct, fmt, d, d, lies, 3857, pq.return_mask, pq.geotiff_write_options()),
                resolve_array_kind: |reads: &[SampleType], is_band_math| {
                    let rule = if is_band_math { ArrayRule::Math { unscale: pq_ref.unscale } } else { ArrayRule::Data { unscale: pq_ref.unscale, resampled: false } };
                    rule.kind(reads, is_band_math.then_some(pq_ref.expr_raw.as_deref()).flatten())
                },
                resolve_planes_kind: |job: &PlanesTile, widest, math| resolve_planes_kind(job)(widest, math),
            };
            render_web_mercator_mosaic_tile(&engine.tiler, &params, cb).await
        };
        let made = if validate_read_sources {
            cached_first_tile(engine, cache_key, render).await
        } else {
            engine.tile_cache.get_or_render(cache_key, render).await
        }.map_err(|e| engine_error(&e))?;
        let (west, south, east, north) = tile_bounds_3857(tile);
        Ok(placed(to_http_response_cached(engine, Ok(made), ctx.if_none_match), [west, south, east, north], 3857))
    }.await;
    match res { Ok(r) | Err(r) => r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn extensionless_mosaic_tile_selects_format_from_coverage() {
        use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
        use cogzilla_tiler::deps::tiff::fixture::GeoTiffBuilder;
        use http_body_util::BodyExt;
        use serde_json::json;

        let pg = PgStac::new(PgStacConfig::from_connection_string("postgresql://localhost/test").unwrap()).unwrap();
        let search = SearchRecord { hash: "auto".into(), search: json!({}), where_clause: None,
            orderby: None, lastused: None, usecount: None, metadata: json!({}) };
        let engine = Arc::new(TileEngine::new(1 << 20));
        let coord = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(coord);
        for (bands, east, mime, signature) in [
            (1, e + (e - w), "image/jpeg", &[0xff, 0xd8][..]),
            (3, (w + e) / 2.0, "image/png", &b"\x89PNG"[..]),
        ] {
            let file = std::env::temp_dir().join(format!("cogzilla-auto-tile-{}-{bands}.tif", std::process::id()));
            let tif = GeoTiffBuilder::new(64, 64).epsg(3857).bounds([w - (e - w), s - (n - s), east, n + (n - s)])
                .build_typed_f64_fn(SampleType::Uint8, bands, |_, _, _| 100.0);
            std::fs::write(&file, tif).unwrap();
            let items = Arc::new(vec![MosaicItem { id: "item".into(), collection: None, bbox: None, self_href: None,
                assets: [("data".into(), json!({"href": file}))].into() }]);
            let raw_query = "assets=data&resampling=bilinear";
            let q = crate::http::query::parse_searches_request(raw_query);
            let ctx = Ctx { engine: &engine, host: "localhost", forwarded_prefix: "", path: "/searches/auto/tiles/WebMercatorQuad/2/1/1",
                raw_query, query_pairs: &q.pairs, if_none_match: None, only: Some(&items) };
            let req = PgTileReq { source: MosaicSource::Registered(&search), scale: None, ext: "" };
            let resp = tile(&ctx, &pg, coord, &req, q.common, &q.pairs).await;
            std::fs::remove_file(file).unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()["content-type"], mime);
            assert!(resp.into_body().collect().await.unwrap().to_bytes().starts_with(signature));
        }
    }

    #[tokio::test]
    async fn neighboring_first_tiles_use_declared_or_inferred_dtype_without_opening_the_tail() {
        use bytes::Bytes;
        use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
        use cogzilla_tiler::deps::io::test_http::{MockHttpServer, MockResponse};
        use cogzilla_tiler::deps::tiff::fixture::GeoTiffBuilder;
        use http_body_util::{BodyExt, Full};
        use hyper::{Method, Request};
        use serde_json::json;
        use std::sync::Mutex;

        let left = TileCoord { z: 2, x: 1, y: 1 };
        let right = TileCoord { x: 2, ..left };
        let (w, s, _, n) = tile_bounds_3857(left);
        let (_, _, e, _) = tile_bounds_3857(right);
        let fixture = GeoTiffBuilder::new(32, 16).epsg(3857).bounds([w, s, e, n]);
        let front = fixture.clone().nodata(Some(0.0)).build_typed_f64_fn(
            SampleType::Float32, 1, |_, x, _| if x < 24 { 7.25 } else { 0.0 },
        );
        let precise = 16_777_217.25;
        let wide = fixture.build_typed_f64_fn(SampleType::Float64, 1, |_, _, _| precise);
        let catalog = |urls: &[String]| json!({
            "mosaicjson": "0.0.3", "minzoom": 2, "maxzoom": 2, "quadkey_zoom": 2,
            "bounds": [-180, -85, 180, 85], "tiles": { "03": urls, "12": urls }
        });
        let requests = Arc::new(Mutex::new(Vec::new()));
        let origin = MockHttpServer::spawn_with_addr({
            let requests = Arc::clone(&requests);
            move |addr| {
                let urls = ["front", "wide", "tail"].map(|id| format!("http://{addr}/{id}.tif"));
                let doc = catalog(&urls).to_string().into_bytes();
                move |req| {
                    if req.path.ends_with(".tif") {
                        requests.lock().unwrap().push(req.path.clone());
                    }
                    match req.path.as_str() {
                        "/catalog.json" => MockResponse::ok(doc.clone()).header("Content-Type", "application/json"),
                        "/front.tif" => MockResponse::range_bytes(&req, &front),
                        "/wide.tif" => MockResponse::range_bytes(&req, &wide),
                        _ => MockResponse::status(404, ""),
                    }
                }
            }
        }).await;
        let urls = ["front", "wide", "tail"].map(|id| format!("{}/{id}.tif", origin.url()));
        let items = Arc::new(urls.iter().enumerate().map(|(i, href)| MosaicItem {
            id: i.to_string(), collection: Some("neighbors".into()), bbox: None,
            assets: [("data".into(), json!({ "href": href }))].into(), self_href: None,
        }).collect::<Vec<_>>());
        let pg = PgStac::new(PgStacConfig::from_connection_string(
            "postgresql://postgres@127.0.0.1:1/postgres?sslmode=disable",
        ).unwrap()).unwrap();
        let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
        let mut search = SearchRecord {
            hash: "neighbors".into(), search: json!({}), where_clause: None, orderby: None,
            lastused: None, usecount: None, metadata: json!({}),
        };

        for (name, default, requested_dtype) in [
            ("inferred", false, None),
            ("request", false, Some("float64")),
            ("declared", true, None),
            ("override", true, Some("float32")),
        ] {
            let mut registration = json!({ "name": name, "catalog": catalog(&urls) });
            search.metadata = json!({});
            if default {
                registration["output_dtype"] = json!("float64");
                search.metadata = json!({"cogzilla": {"output_dtype": "float64"}});
            }
            let register = Request::builder().method(Method::POST).uri("/mosaic/register")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(registration.to_string()))).unwrap();
            let response = crate::handle_request(Arc::clone(&engine), register).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            if default {
                let req = Request::builder().uri(format!("/mosaic/{name}/info"))
                    .body(Full::new(Bytes::new())).unwrap();
                let info = crate::handle_request(Arc::clone(&engine), req).await.unwrap();
                let body = info.into_body().collect().await.unwrap().to_bytes();
                assert_eq!(serde_json::from_slice::<serde_json::Value>(&body).unwrap()["output_dtype"], "float64");
            }

            let mut routes = vec![format!("/mosaic/{name}"), "/searches/neighbors".into()];
            if !default { routes.push("/mosaicjson".into()); }
            for base in routes {
                for (ext, resampling) in [("npy", "nearest"), ("npy", "bilinear"), ("tif", "nearest")] {
                    // Cold sources on each left tile make an accidental tail scan observable.
                    engine.store.clear_open_uris();
                    engine.sync_tile_cache_epoch();
                    for coord in [left, right] {
                        let is_left = coord.x == left.x;
                        let expect_f64 = requested_dtype.map_or(default || !is_left, |dtype| dtype == "float64");
                        let mut query = format!("return_mask=false&resampling={resampling}&reproject={resampling}");
                        let pgstac = base.starts_with("/searches/");
                        if pgstac { query.push_str("&assets=data"); }
                        if base == "/mosaicjson" { query.push_str(&format!("&url={}/catalog.json", origin.url())); }
                        if let Some(dtype) = requested_dtype { query.push_str(&format!("&output_dtype={dtype}")); }
                        let path = format!("{base}/tiles/WebMercatorQuad/{}/{}/{}.{ext}", coord.z, coord.x, coord.y);
                        requests.lock().unwrap().clear();
                        let response = if pgstac {
                            let pairs = super::super::query_pairs(&query);
                            let ctx = Ctx { engine: &engine, host: "localhost", forwarded_prefix: "", path: &path,
                                raw_query: &query, query_pairs: &pairs, if_none_match: None, only: Some(&items) };
                            let req = PgTileReq { source: MosaicSource::Registered(&search), scale: None, ext };
                            tile(&ctx, &pg, coord, &req, crate::http::query::parse_query(Some(&query)), &pairs).await
                        } else {
                            let req = Request::builder().uri(format!("{path}?{query}"))
                                .body(Full::new(Bytes::new())).unwrap();
                            crate::handle_request(Arc::clone(&engine), req).await.unwrap()
                        };
                        let status = response.status();
                        let bytes = response.into_body().collect().await.unwrap().to_bytes();
                        assert_eq!(status, StatusCode::OK, "{path}: {}", String::from_utf8_lossy(&bytes));
                        let start = if ext == "npy" {
                            let start = 10 + usize::from(u16::from_le_bytes(bytes[8..10].try_into().unwrap()));
                            let header = std::str::from_utf8(&bytes[10..start]).unwrap();
                            assert!(header.contains(if expect_f64 { "'<f8'" } else { "'<f4'" }), "{path}: {header}");
                            start
                        } else {
                            let tif = cogzilla_tiler::deps::tiff::parser::parse_cog(&bytes).unwrap();
                            let ifd = tif.full_res();
                            let expected = if expect_f64 { SampleType::Float64 } else { SampleType::Float32 };
                            assert_eq!(ifd.sample_type, expected, "{path}");
                            ifd.tile_offsets[0] as usize
                        };
                        let pixel = 200;
                        let sample = if expect_f64 {
                            let pos = start + pixel * 8;
                            f64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())
                        } else {
                            let pos = start + pixel * 4;
                            f64::from(f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()))
                        };
                        let expected = if is_left { 7.25 } else if expect_f64 { precise } else { f64::from(precise as f32) };
                        assert_eq!(sample, expected, "{path}");
                        let opened = requests.lock().unwrap();
                        assert!(!opened.is_empty());
                        assert!(opened.iter().all(|path| path == "/front.tif" || (!is_left && path == "/wide.tif")), "{path}: {opened:?}");
                        assert_eq!(opened.iter().any(|path| path == "/wide.tif"), !is_left, "{path}: {opened:?}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn first_tile_revalidates_only_the_versions_used_to_render_it() {
        use cogzilla_pgstac::{MosaicItem, PgStacConfig, SearchRecord};
        use cogzilla_tiler::deps::io::{CogStore, test_http::{MockHttpServer, MockResponse}};
        use cogzilla_tiler::deps::tiff::fixture::GeoTiffBuilder;
        use http_body_util::BodyExt;
        use hyper::header::ETAG;
        use serde_json::json;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicU8, Ordering};
        use std::time::Duration;

        let coord = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(coord);
        let fixture = GeoTiffBuilder::new(8, 8).epsg(3857).bounds([w, s, e, n]);
        let a = fixture.clone().nodata(Some(0.0)).build_typed_f64_fn(
            SampleType::Uint8, 1, |_, x, _| if x < 4 { 7.0 } else { 0.0 },
        );
        let a_outside = fixture.clone().bounds([e + 1000.0, s, e + 2000.0, n])
            .build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 7.0);
        let a_full = fixture.clone().build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 31.0);
        let b1 = fixture.clone().build_typed_f64_fn(SampleType::Int32, 1, |_, _, _| 16_777_217.0);
        let b2 = fixture.clone().build_typed_f64_fn(SampleType::Int32, 1, |_, _, _| 16_777_219.0);
        let c = fixture.build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 42.0);
        let a_version = Arc::new(AtomicU8::new(0));
        let b_version = Arc::new(AtomicU8::new(0));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let server = MockHttpServer::spawn({
            let a_version = Arc::clone(&a_version);
            let b_version = Arc::clone(&b_version);
            let requests = Arc::clone(&requests);
            move |request| {
                requests.lock().unwrap().push(request.path.clone());
                let (etag, data) = match request.path.as_str() {
                    "/a.tif" => match a_version.load(Ordering::SeqCst) {
                        0 => (r#""a1""#, &a),
                        1 => (r#""a2""#, &a_outside),
                        _ => (r#""a3""#, &a_full),
                    },
                    "/b.tif" => match b_version.load(Ordering::SeqCst) {
                        0 => (r#""b1""#, &b1),
                        1 => (r#""b2""#, &b2),
                        _ => return MockResponse::status(404, ""),
                    },
                    "/c.tif" => (r#""c1""#, &c),
                    _ => return MockResponse::status(404, ""),
                };
                let response = if request.header("if-none-match") == Some(etag) {
                    MockResponse::status(304, "")
                } else {
                    MockResponse::range_bytes(&request, data)
                };
                response.header("ETag", etag)
            }
        }).await;
        let items = Arc::new(["a", "b", "c"].into_iter().map(|id| MosaicItem {
            id: id.into(),
            collection: Some("test".into()),
            bbox: None,
            assets: [("data".into(), json!({ "href": format!("{}/{id}.tif", server.url()) }))].into(),
            self_href: None,
        }).collect::<Vec<_>>());
        let pg = PgStac::new(PgStacConfig::from_connection_string(
            "postgresql://postgres@127.0.0.1:1/postgres?sslmode=disable",
        ).unwrap()).unwrap();
        let search = SearchRecord {
            hash: "first-cache-test".into(),
            search: json!({}),
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: json!({}),
        };
        let read_wide_pixel = |npy: &[u8], pixel: usize| {
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            assert!(std::str::from_utf8(&npy[10..start]).unwrap().contains("<i4"));
            let offset = start + 4 * pixel;
            i32::from_le_bytes(npy[offset..offset + 4].try_into().unwrap())
        };
        for resampling in ["nearest", "bilinear"] {
            a_version.store(0, Ordering::SeqCst);
            b_version.store(0, Ordering::SeqCst);
            requests.lock().unwrap().clear();
            let mut store = CogStore::new(4 * 1024 * 1024);
            store.remote_cache_ttl = Duration::ZERO;
            let engine = Arc::new(TileEngine::with_store_and_tile_cache(
                Arc::new(store), 4 * 1024 * 1024,
            ));
            let query = format!("assets=data&return_mask=false&resampling={resampling}&reproject={resampling}");
            let request = async |items: &Arc<Vec<MosaicItem>>, if_none_match: Option<&str>, raw_query: &str| {
                let pairs = super::super::query_pairs(raw_query);
                let ctx = Ctx {
                    engine: &engine,
                    host: "localhost",
                    forwarded_prefix: "",
                    path: "/collections/test/tiles/WebMercatorQuad/2/1/1.npy",
                    raw_query,
                    query_pairs: &pairs,
                    if_none_match,
                    only: Some(items),
                };
                let req = PgTileReq {
                    source: MosaicSource::Ephemeral(&search),
                    scale: None,
                    ext: "npy",
                };
                tile(&ctx, &pg, coord, &req, crate::http::query::parse_query(Some(raw_query)), &pairs).await
            };

            let first = request(&items, None, &query).await;
            assert_eq!(first.status(), StatusCode::OK);
            let etag = first.headers()[ETAG].to_str().unwrap().to_owned();
            let npy = first.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(read_wide_pixel(&npy, 0), 7);
            assert_eq!(read_wide_pixel(&npy, 200), 16_777_217);
            assert_eq!(engine.tile_cache.misses.load(Ordering::Relaxed), 1);
            assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));

            requests.lock().unwrap().clear();
            assert_eq!(request(&items, Some(&etag), &query).await.status(), StatusCode::NOT_MODIFIED);
            let mut checked = std::mem::take(&mut *requests.lock().unwrap());
            checked.sort();
            assert_eq!(checked, ["/a.tif", "/b.tif"]);
            assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);

            // The legacy Highest preflight sees the unknown tail. It must not
            // evict the First entry while Highest renders its own tile.
            let highest = format!("{query}&pixel_selection=highest");
            assert_eq!(request(&items, None, &highest).await.status(), StatusCode::OK);
            assert_eq!(request(&items, Some(&etag), &query).await.status(), StatusCode::NOT_MODIFIED);
            assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 2);

            // Invalidating C now evicts the legacy tile, but keeps First warm.
            let tail_uri = format!("{}/c.tif", server.url());
            let tail = engine.store.open_uri(&tail_uri).await.unwrap();
            engine.store.invalidate_uri(&tail_uri, Some(tail.source_id));
            requests.lock().unwrap().clear();
            assert_eq!(request(&items, Some(&etag), &query).await.status(), StatusCode::NOT_MODIFIED);
            assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));
            assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 3);

            b_version.store(1, Ordering::SeqCst);
            let changed = request(&items, Some(&etag), &query).await;
            assert_eq!(changed.status(), StatusCode::OK);
            let changed_etag = changed.headers()[ETAG].to_str().unwrap().to_owned();
            assert_ne!(changed_etag, etag);
            assert_eq!(
                read_wide_pixel(&changed.into_body().collect().await.unwrap().to_bytes(), 200),
                16_777_219,
            );

            b_version.store(2, Ordering::SeqCst);
            let unavailable = request(&items, Some(&changed_etag), &query).await;
            assert!(unavailable.status().is_client_error() || unavailable.status().is_server_error());
            assert!(!requests.lock().unwrap().iter().any(|path| path == "/c.tif"));
            b_version.store(1, Ordering::SeqCst);

            // A was consulted but supplies no pixels when its georeferencing
            // moves it outside the tile. Its next revision must still miss.
            a_version.store(1, Ordering::SeqCst);
            let outside = request(&items, None, &query).await;
            assert_eq!(outside.status(), StatusCode::OK);
            let outside_etag = outside.headers()[ETAG].to_str().unwrap().to_owned();
            assert_eq!(
                read_wide_pixel(&outside.into_body().collect().await.unwrap().to_bytes(), 0),
                16_777_219,
            );
            a_version.store(2, Ordering::SeqCst);
            let full = request(&items, Some(&outside_etag), &query).await;
            assert_eq!(full.status(), StatusCode::OK);
            let npy = full.into_body().collect().await.unwrap().to_bytes();
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            assert!(std::str::from_utf8(&npy[10..start]).unwrap().contains("|u1"));
            assert!(npy[start..].iter().all(|&value| value == 31));

            let reordered = Arc::new(vec![items[2].clone(), items[0].clone(), items[1].clone()]);
            requests.lock().unwrap().clear();
            let reordered = request(&reordered, None, &query).await;
            assert_eq!(reordered.status(), StatusCode::OK);
            let npy = reordered.into_body().collect().await.unwrap().to_bytes();
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            assert!(std::str::from_utf8(&npy[10..start]).unwrap().contains("|u1"));
            assert!(npy[start..].iter().all(|&value| value == 42));
            assert!(requests.lock().unwrap().iter().all(|path| path == "/c.tif"));
        }
    }

    #[test]
    fn checked_tile_side_rejects_out_of_range_and_overflowing_scale() {
        assert_eq!(checked_tile_side(None, 256).unwrap(), 256);
        assert_eq!(checked_tile_side(Some(1), 256).unwrap(), 256);
        assert_eq!(checked_tile_side(Some(8), 256).unwrap(), 2048);

        // Zero, >8, huge @999999999x, and wraparound-to-256 (2^24 + 1) must all return 400.
        for bad in [0u32, 9, 16_777_217, 999_999_999, u32::MAX] {
            let resp = checked_tile_side(Some(bad), 256).unwrap_err();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "scale={bad}");
        }
    }

    #[test]
    fn checked_tile_side_respects_max_tilesize() {
        assert_eq!(checked_tile_side_with_max(Some(1), 256, 512).unwrap(), 256);
        assert_eq!(checked_tile_side_with_max(Some(2), 256, 512).unwrap(), 512);
        // @3x = 768 and @8x = 2048 must be rejected when max_tilesize = 512.
        for scale in [3u32, 4, 8] {
            let resp = checked_tile_side_with_max(Some(scale), 256, 512).unwrap_err();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "scale=@{scale}x with max_ts=512");
        }
        // Default tile_size exceeding max_tilesize or 0 must also be rejected.
        assert_eq!(checked_tile_side_with_max(None, 1024, 512).unwrap_err().status(), StatusCode::BAD_REQUEST);
        assert_eq!(checked_tile_side_with_max(None, 0, 512).unwrap_err().status(), StatusCode::BAD_REQUEST);
    }
}
