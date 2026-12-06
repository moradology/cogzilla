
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
mod tests;
