//! Thin mosaic tile rendering and zonal statistics HTTP handlers backed by
//! [`MosaicReader`](cogzilla_tiler::MosaicReader) (`DatasetReader`).

use crate::engine::TileEngine;
use crate::http::Resp;
use crate::http::array_resolve::{
    ArrayAsked, array_asked, finalize_route_output, mosaic_array_in_its_type,
};
use crate::http::format::{ScientificJxlKind, output_inputs};
use crate::http::geo::bbox_to_wgs84;
use crate::http::mosaic_composite::{
    MosaicCompositeTarget, compute_mosaic_empty_polygon_stats,
    compute_mosaic_scenes_statistics_with_fold, render_mosaic_scenes_bbox_composite,
};
use crate::http::mosaic_render::{
    build_mosaic_tile_request, default_raw_band_count, implicit_style_bands,
    open_first_mosaic_scene_cogs, prepare_mosaic_pq, prepare_mosaic_tile_format,
    render_mosaic_scenes_styled_with_coverage, scene_default_bands_and_dtype,
    validate_mosaic_tile_params,
};
use crate::http::mosaicjson::{
    MosaicEndpoint, add_count_halo_scenes, mosaic_reader, query_scenes_3857, query_scenes_wgs84,
};
use crate::http::ogc::{TileRequestParams, build_stats_options};
use crate::http::parsing::parse_tile_path;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{
    TileGridPlan, build_tile_geobox, cached_mosaic_tile_with_disposition,
    ensure_sources_fresh_for_cache,
};
use crate::http::responses::{attach_tile_geo_headers, to_http_response, to_http_response_cached};
use crate::http::statistics::FailedAssetSink;
use crate::stats::{PolygonMask, encode_auto_image};
use crate::tile_cache::{TileHeaders, TileKey};
use bytes::Bytes;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::mosaic::catalog_ops::ResolvedMosaic;
use cogzilla_tiler::mosaic::catalog_ops::{empty_mosaic_tile_bytes, empty_mosaic_tile_error};
use cogzilla_tiler::mosaic::engine::MAX_MOSAIC_SCENES_PER_TILE;
use cogzilla_tiler::mosaic::render_ops::MosaicHeaders;
use cogzilla_tiler::{OutputFormat, Selection};
use cogzilla_tiler::{RenderPath, RenderPlan, RenderStyle, TilerOutputFormat};
use hyper::{Method, Request};
use std::sync::Arc;

enum MosaicTilePlan {
    WebMercator {
        scenes: Vec<Vec<String>>,
        allow_fast: bool,
    },
    OtherTms {
        epsg: u16,
        dst_crs: Box<cogzilla_tiler::CrsModel>,
        wgs: [f64; 4],
        scenes: Vec<Vec<String>>,
    },
}

fn empty_default_bands(pq: &ParsedQuery) -> u16 {
    let assumed = if !pq.assets.is_empty() {
        pq.assets.len().min(16) as u16
    } else if pq.bidx.is_empty() && (pq.colormap_explicit || pq.custom_colormap_json.is_some()) {
        1
    } else {
        3
    };
    // With no scene metadata, explicit band numbers describe an assumed source layout.
    if pq.pixel_selection.by_last_band() || pq.pixel_selection == Selection::Count {
        assumed.max(pq.bidx.iter().copied().max().unwrap_or(0))
    } else {
        assumed
    }
}

#[derive(Debug, Clone, Copy)]
struct EmptyMosaicTileSpec<'a> {
    tms: &'a str,
    tile: TileCoord,
    tile_wgs: [f64; 4],
    empty_as_200: bool,
    fmt: OutputFormat,
    ct: &'static str,
    auto_fmt: bool,
    out_dim: u32,
    bbox: [f64; 4],
    epsg: u16,
}

fn handle_empty_mosaic_tile(
    mosaic: &ResolvedMosaic,
    spec: &EmptyMosaicTileSpec<'_>,
    bands: &RenderStyle,
    pq: &ParsedQuery,
    output_dtype: Option<SampleType>,
) -> Result<(Bytes, &'static str), TilerError> {
    let EmptyMosaicTileSpec {
        tms,
        tile,
        tile_wgs,
        empty_as_200,
        fmt,
        ct,
        auto_fmt,
        out_dim,
        bbox,
        epsg,
    } = *spec;
    if !empty_as_200 {
        return Err(empty_mosaic_tile_error(
            mosaic, tms, tile.z, tile.x, tile.y, tile_wgs,
        ));
    }
    let geotiff = ct == crate::http::format::GEOTIFF_CONTENT_TYPE;
    let numeric = (geotiff || fmt == OutputFormat::Npy) && !crate::http::array_type::shown(pq);
    let selection_dtype = cogzilla_tiler::output::array::mosaic_output_dtype(
        pq.pixel_selection,
        cogzilla_tiler::array_type::ArrayRule::of(pq).as_ref(),
        geotiff,
    );
    // An algorithm on the count has its own bands. Any other count is one band.
    let on_count = pq.pixel_selection == Selection::Count
        && pq.algorithm.is_some()
        && pq.registered_algorithm.is_none();
    let raw_bands = if on_count {
        bands.output_bands()
    } else {
        default_raw_band_count(bands, pq.pixel_selection)
    };
    if let Some(kind) = output_dtype.or(selection_dtype.filter(|_| numeric)) {
        let dim = out_dim as usize;
        let bands = raw_bands;
        let npy = cogzilla_tiler::encode_npy_typed_f64(
            &vec![f64::NAN; bands * dim * dim],
            bands,
            dim,
            dim,
            kind,
            pq.nodata,
            pq.return_mask,
        );
        let grid = cogzilla_tiler::output::finalize::FinalGrid {
            width: out_dim,
            height: out_dim,
            bbox,
            epsg,
            return_mask: pq.return_mask,
            tiff_options: pq.geotiff_write_options(),
        };
        let dst = if geotiff {
            cogzilla_tiler::output::finalize::FinalDestination::GeoTiff { grid, nodata: None }
        } else {
            cogzilla_tiler::output::finalize::FinalDestination::Passthrough(ct)
        };
        return cogzilla_tiler::output::finalize::finalize_staged(
            cogzilla_tiler::output::finalize::StagedInput::Npy {
                bytes: npy,
                width: out_dim,
                height: out_dim,
            },
            dst,
        );
    }
    if auto_fmt {
        let raw = if let Some(fill) = bands.terrain_nodata_fill() {
            cogzilla_tiler::empty_terrain_tile_bytes(out_dim, fill, OutputFormat::RawRgba)
        } else {
            cogzilla_tiler::empty_tile_bytes(out_dim, OutputFormat::RawRgba, 3)
        };
        return Ok(encode_auto_image(
            out_dim as usize,
            out_dim as usize,
            &raw,
            pq.jpeg_quality,
            pq.return_mask,
        ));
    }
    let b = if let Some(fill) = bands.terrain_nodata_fill() {
        cogzilla_tiler::empty_terrain_tile_bytes(out_dim, fill, fmt)
    } else {
        empty_mosaic_tile_bytes(fmt, out_dim, raw_bands, pq.return_mask)
    };
    let empty_jxl_kind = (ct == "image/jxl"
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32))
    .then_some(match fmt {
        OutputFormat::Npy => ScientificJxlKind::Uint16,
        _ => ScientificJxlKind::Float32,
    });
    finalize_route_output(
        b,
        ct,
        fmt,
        empty_jxl_kind,
        false,
        out_dim,
        out_dim,
        bbox,
        epsg,
        pq.jpeg_quality,
        pq.return_mask,
        None,
        pq.geotiff_write_options(),
    )
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MosaicTileReq<'a> {
    pub(super) tms: &'a str,
    pub(super) zs: &'a str,
    pub(super) xs: &'a str,
    pub(super) ys: &'a str,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) last_seg: Option<&'a str>,
    pub(super) if_none_match: Option<&'a str>,
}

pub(super) async fn render_mosaic_endpoint_tile(
    engine: &Arc<TileEngine>,
    endpoint: &MosaicEndpoint,
    req: &MosaicTileReq<'_>,
    pq: &ParsedQuery,
) -> Resp {
    let MosaicTileReq {
        tms,
        zs,
        xs,
        ys,
        path,
        raw_query,
        last_seg,
        if_none_match,
    } = *req;
    let eff_pq = match prepare_mosaic_pq(pq) {
        Ok(p) => p,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let (pq, empty_as_200) = (eff_pq.as_ref(), endpoint.empty_tile_as_200());

    let (mosaic, source_id, default_dtype) = match endpoint.resolve_with_source_id(engine).await {
        Ok(m) => m,
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };
    let Some((z, x, y, sc, ext)) = parse_tile_path(zs, xs, ys) else {
        return to_http_response(
            engine,
            Err(TilerError::BadRequest(format!(
                "invalid /{}/tiles coordinate path",
                endpoint.prefix()
            ))),
            if_none_match,
        );
    };
    if z > 30 {
        return to_http_response(
            engine,
            Err(TilerError::OutOfBounds(format!(
                "invalid zoom level z={z} (expected 0..=30)"
            ))),
            if_none_match,
        );
    }

    let (tile, auto_fmt) = (
        TileCoord::new(z, x, y),
        crate::http::format::FormatRequest::is_auto_request(ext, pq),
    );
    let output_dtype =
        match crate::http::mosaic_render::resolve_output_dtype(pq, ext, default_dtype) {
            Ok(dtype) => dtype,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
    let infer_first = crate::http::mosaic_render::infer_first_dtype(pq, ext);
    let native_dtype =
        output_dtype.or_else(|| (infer_first && pq.unscale).then_some(SampleType::Float32));
    let Some(tms_def) = cogzilla_tiler::lookup_tms(tms) else {
        return to_http_response(
            engine,
            Err(TilerError::NotFound(format!(
                "unknown TileMatrixSet '{tms}'"
            ))),
            if_none_match,
        );
    };
    let base_ts = if tms == "WebMercatorQuad" {
        256
    } else {
        tms_def
            .matrix(z)
            .map_or(256, |m| m.tile_width.clamp(64, 4096))
    };
    let eff_ts = match sc {
        Some(s) if (1..=4).contains(&s) => s.saturating_mul(base_ts),
        _ if pq.has_explicit_tile_size() => pq.tile_size,
        _ => base_ts,
    };
    let grid = match build_tile_geobox(tms_def, tms, z, x, y, eff_ts, pq.buffer) {
        Ok(g) => g,
        Err(e) if e.is_outside_coverage() => {
            return to_http_response(
                engine,
                Err(TilerError::OutOfBounds(format!(
                    "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
                ))),
                if_none_match,
            );
        }
        Err(e) => return to_http_response(engine, Err(e), if_none_match),
    };

    let plan = if tms != "WebMercatorQuad" {
        let dst_crs = match tms_def.crs_model() {
            Ok(c) => c,
            Err(e) => return to_http_response(engine, Err(e.into()), if_none_match),
        };
        let wgs = match bbox_to_wgs84(grid.out_bbox, Some(&dst_crs)) {
            Ok(w) => w,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        let (_, mut scenes) = match query_scenes_wgs84(&mosaic, wgs, pq, None).await {
            Ok(res) => res,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        let dims = (grid.out_dim, grid.out_dim);
        if let Err(e) =
            add_count_halo_scenes(&mosaic, pq, &mut scenes, grid.out_bbox, &dst_crs, dims).await
        {
            return to_http_response(engine, Err(e), if_none_match);
        }
        MosaicTilePlan::OtherTms {
            epsg: u16::try_from(tms_def.epsg).unwrap_or(0),
            dst_crs: Box::new(dst_crs),
            wgs,
            scenes,
        }
    } else {
        let (_, mut scenes) = match query_scenes_3857(
            &mosaic,
            grid.out_bbox,
            pq,
            cogzilla_tiler::SampleGrid::for_image(grid.out_dim, grid.out_dim, true),
        )
        .await
        {
            Ok(res) => res,
            Err(e) => return to_http_response(engine, Err(e), if_none_match),
        };
        if let Err(e) = add_count_halo_scenes(
            &mosaic,
            pq,
            &mut scenes,
            grid.out_bbox,
            &cogzilla_tiler::CrsModel::WEB_MERCATOR,
            (grid.out_dim, grid.out_dim),
        )
        .await
        {
            return to_http_response(engine, Err(e), if_none_match);
        }
        let allow_fast = scenes.len() <= MAX_MOSAIC_SCENES_PER_TILE;
        scenes.truncate(MAX_MOSAIC_SCENES_PER_TILE);
        MosaicTilePlan::WebMercator { scenes, allow_fast }
    };

    let cache_key = match output_dtype {
        Some(dtype) => format!(
            "{path}?{raw_query}{source_id}|output_dtype={}",
            dtype.numpy_name()
        ),
        None => format!("{path}?{raw_query}{source_id}"),
    };

    if pq.dem_url.is_some() {
        let _ = ensure_sources_fresh_for_cache(engine, &[], pq.dem_url.as_deref()).await;
    }

    // Empty tiles depend only on the catalog revision already in the key.
    let (MosaicTilePlan::WebMercator { scenes, .. } | MosaicTilePlan::OtherTms { scenes, .. }) =
        &plan;
    let empty = scenes.is_empty();
    // `Selection::First` over a catalog can query again without coverage pruning, and then read
    // scenes this plan does not name.
    let may_requery = !empty
        && matches!(plan, MosaicTilePlan::WebMercator { .. })
        && !matches!(mosaic, ResolvedMosaic::MosaicJson(_))
        && pq.pixel_selection == Selection::First;
    let cache_key = if may_requery {
        cache_key.into()
    } else {
        let mosaic_url = match endpoint {
            MosaicEndpoint::MosaicJson { url } => url.as_ref(),
            MosaicEndpoint::StatelessGeoParquet { url } => Some(url),
            // No URL to name; the catalog's revision is in the key.
            MosaicEndpoint::NamedCatalog { .. } => None,
        };
        let other = mosaic_url.into_iter().chain(&pq.dem_url);
        TileKey::scoped_with_reads(cache_key, scenes.iter().flatten(), other)
    };
    let cached = cached_mosaic_tile_with_disposition(engine, cache_key, !empty, || {
        Box::pin(async {
            let TileGridPlan {
                geobox,
                out_dim,
                out_bbox,
                ..
            } = grid;
            let empty_tile = |tms_id: &str, tile_wgs: [f64; 4], epsg: u16| {
                let (mut treq, ct, _) = build_mosaic_tile_request(
                    engine,
                    pq,
                    &TileRequestParams {
                        tile,
                        scale_opt: sc,
                        ext_opt: ext,
                        default_bands: empty_default_bands(pq).into(),
                        sample_type: cogzilla_tiler::SampleType::Uint8,
                    },
                    tms_id,
                    None,
                    tms_id != "WebMercatorQuad",
                )?;
                validate_mosaic_tile_params(pq, treq.tile_size)?;
                if auto_fmt {
                    treq.format = OutputFormat::RawRgba;
                }
                let (bytes, ct) = handle_empty_mosaic_tile(
                    &mosaic,
                    &EmptyMosaicTileSpec {
                        tms: tms_id,
                        tile,
                        tile_wgs,
                        empty_as_200,
                        fmt: treq.format,
                        ct,
                        auto_fmt,
                        out_dim,
                        bbox: out_bbox,
                        epsg,
                    },
                    &treq.style,
                    pq,
                    output_dtype,
                )?;
                Ok((bytes, ct, TileHeaders::default()))
            };
            match plan {
                MosaicTilePlan::OtherTms {
                    epsg,
                    dst_crs,
                    wgs,
                    scenes,
                } => {
                    if scenes.is_empty() {
                        return empty_tile(tms, wgs, epsg);
                    }
                    let changes_layout =
                        pq.pixel_selection.by_last_band() || pq.pixel_selection == Selection::Count;
                    let (default_bands, sample_type) = if changes_layout {
                        let first = open_first_mosaic_scene_cogs(engine, &scenes).await?;
                        scene_default_bands_and_dtype(&first)
                    } else {
                        (
                            empty_default_bands(pq).into(),
                            cogzilla_tiler::SampleType::Uint8,
                        )
                    };
                    let (mut treq, ct, _) = build_mosaic_tile_request(
                        engine,
                        pq,
                        &TileRequestParams {
                            tile,
                            scale_opt: sc,
                            ext_opt: ext,
                            default_bands,
                            sample_type,
                        },
                        tms,
                        None,
                        true,
                    )?;
                    validate_mosaic_tile_params(pq, treq.tile_size)?;
                    if auto_fmt {
                        treq.format = OutputFormat::RawRgba;
                    }
                    let native_array = output_dtype.is_some() || (infer_first && scenes.len() > 1);
                    let fmt = if native_array {
                        OutputFormat::NpyF64
                    } else {
                        treq.format
                    };
                    let (data, used, failed) = render_mosaic_scenes_bbox_composite(
                        engine,
                        &scenes,
                        &MosaicCompositeTarget {
                            bbox: out_bbox,
                            dst_crs: &dst_crs,
                            out_w: out_dim,
                            out_h: out_dim,
                            poly_mask: None,
                            fmt,
                            ct: if auto_fmt {
                                "application/octet-stream"
                            } else {
                                ct
                            },
                            epsg,
                            tms: Some(tms),
                        },
                        pq,
                        native_dtype.filter(|_| native_array),
                    )
                    .await?;
                    let mut extra_headers = TileHeaders::new();
                    extra_headers.push_assets(&used);
                    extra_headers.push_failed_assets(&failed);
                    if auto_fmt {
                        let (bytes, ct) = encode_auto_image(
                            out_dim as usize,
                            out_dim as usize,
                            &data,
                            pq.jpeg_quality,
                            pq.return_mask,
                        );
                        return Ok((bytes, ct, extra_headers));
                    }
                    let asked = (!native_array)
                        .then(|| array_asked(pq, last_seg.as_ref()))
                        .flatten();
                    Ok((
                        mosaic_array_in_its_type(
                            engine,
                            asked,
                            &used,
                            pq.pixel_selection,
                            fmt,
                            ct,
                            data,
                            None,
                        )
                        .await?,
                        ct,
                        extra_headers,
                    ))
                }
                MosaicTilePlan::WebMercator {
                    scenes,
                    mut allow_fast,
                } => {
                    let buf_bbox = out_bbox;
                    if scenes.is_empty() {
                        return empty_tile(
                            "WebMercatorQuad",
                            cogzilla_tiler::stac::route_ops::mercator_bbox_to_wgs84(buf_bbox),
                            3857,
                        );
                    }

                    let first_cogs =
                        open_first_mosaic_scene_cogs(engine, &scenes[..scenes.len().min(16)])
                            .await?;
                    let (db, st) = scene_default_bands_and_dtype(&first_cogs);
                    let style_bands = implicit_style_bands(pq, db);
                    let first_has_colormap =
                        first_cogs.len() == 1 && first_cogs[0].index.color_map.is_some();
                    let first_on_one_grid = first_cogs.len() == 1
                        || cogzilla_tiler::mosaic::engine::on_one_grid(&first_cogs);
                    let (mut treq, ct, count_read) = build_mosaic_tile_request(
                        engine,
                        pq,
                        &TileRequestParams {
                            tile,
                            scale_opt: sc,
                            ext_opt: ext,
                            default_bands: db,
                            sample_type: st,
                        },
                        "WebMercatorQuad",
                        Some(&first_cogs[0]),
                        false,
                    )?;
                    validate_mosaic_tile_params(pq, treq.tile_size)?;
                    let may_composite =
                        scenes.len() > 1 || !matches!(mosaic, ResolvedMosaic::MosaicJson(_));
                    let native_array = output_dtype.is_some() || (infer_first && may_composite);
                    let headers = if native_array {
                        treq.format = OutputFormat::NpyF64;
                        None
                    } else {
                        prepare_mosaic_tile_format(
                            engine,
                            pq,
                            &mut treq,
                            ct,
                            &scenes,
                            &first_cogs,
                            st,
                            auto_fmt,
                            may_composite,
                        )
                        .await
                    };
                    let fmt = treq.format;

                    let mut cur_scenes = scenes;
                    let mut tried_unpruned = matches!(mosaic, ResolvedMosaic::MosaicJson(_));
                    let (b, failed, common) = loop {
                        let common = cogzilla_tiler::mosaic::render_ops::CommonNodata::default();
                        let mut failed = Vec::new();
                        let probe_unfilled =
                            !tried_unpruned && pq.pixel_selection == Selection::First;
                        let fast_report = if !native_array
                            && allow_fast
                            && first_on_one_grid
                            && (!first_has_colormap || pq.colormap_explicit)
                            && pq.custom_colormap_json.is_none()
                            && pq.registered_colormap.is_none()
                            && pq.registered_algorithm.is_none()
                            && pq.buffer == 0.0
                        {
                            let reader =
                                mosaic_reader(engine, &mosaic, pq).with_style_bands(style_bands);
                            let plan = RenderPlan {
                                style: treq.style.clone(),
                                format: TilerOutputFormat::Raster(treq.format),
                                resample: treq.resample,
                                unscale: pq.unscale,
                                nodata_override: pq.nodata,
                                return_mask: pq.return_mask,
                                buffer_px: 0,
                                custom_colormap: None,
                                custom_algorithm: None,
                                color_formula: pq.parse_color_formula()?,
                                ortho: pq.ortho_options(),
                            };
                            Box::pin(reader.try_render_fast_scenes_with_coverage(
                                &cur_scenes,
                                &geobox,
                                &plan,
                                probe_unfilled,
                            ))
                            .await?
                        } else {
                            None
                        };
                        let (b, has_unfilled_pixels) = if let Some(report) = fast_report {
                            debug_assert_ne!(report.output.path, RenderPath::Generic);
                            failed = report.failed_assets;
                            let unfilled = treq.style.terrain_nodata_fill().is_some()
                                || report.has_unfilled_pixels;
                            (report.output.bytes, unfilled)
                        } else {
                            let rendered = Box::pin(render_mosaic_scenes_styled_with_coverage(
                                engine,
                                &cur_scenes,
                                treq.clone(),
                                count_read.clone(),
                                pq,
                                first_has_colormap,
                                first_on_one_grid,
                                probe_unfilled,
                                &mut failed,
                                (ct == crate::http::format::GEOTIFF_CONTENT_TYPE
                                    && !pq.return_mask)
                                    .then_some(&common),
                                headers.as_ref(),
                                native_dtype.filter(|_| native_array),
                                style_bands,
                            ))
                            .await?;
                            (rendered.bytes, rendered.has_unfilled_pixels)
                        };
                        // Two-phase coverage-pruning fallback for `Selection::First`:
                        // Catalog footprint pruning avoids reading rear Parquet row groups when front
                        // scenes fill 100% of pixels, but front scenes may contain nodata/cloud holes.
                        // If any pixel remains unfilled (tracked before `return_mask=false` strips
                        // alpha/mask), re-query without coverage pruning and re-render if
                        // it changes which scenes are admitted to the tile.
                        if probe_unfilled && has_unfilled_pixels {
                            tried_unpruned = true;
                            let (_, mut unpruned_scenes) =
                                Box::pin(query_scenes_3857(&mosaic, buf_bbox, pq, None)).await?;
                            let unpruned_allows_fast =
                                unpruned_scenes.len() <= MAX_MOSAIC_SCENES_PER_TILE;
                            unpruned_scenes.truncate(MAX_MOSAIC_SCENES_PER_TILE);
                            if unpruned_scenes != cur_scenes {
                                allow_fast = unpruned_allows_fast;
                                cur_scenes = unpruned_scenes;
                                continue;
                            }
                            // No rear scenes exist. If the single-scene probe forced `return_mask=true`
                            // on a `return_mask=false` request, re-render once unmasked so raw RGB/band
                            // values behind `alpha == 0` / nodata are preserved (parity with `/cog/tiles`).
                            if cur_scenes.len() == 1 && !pq.return_mask {
                                continue;
                            }
                        }
                        break (b, failed, common);
                    };
                    let eff_st = headers
                        .as_ref()
                        .and_then(|h| h.sample_types().resolve())
                        .unwrap_or(st);
                    let first_cog = first_cogs.first().map(Arc::as_ref);
                    let jxl_kind = cogzilla_tiler::output::select::wants_scientific_jxl(
                        fmt,
                        ct,
                        &output_inputs(pq, first_cog, &treq.style),
                        first_cog,
                        &treq.style,
                        eff_st,
                    )?;
                    finalize_mosaic_tile_output(
                        engine,
                        pq,
                        b,
                        MosaicTileFinalizeSpec {
                            ct,
                            fmt,
                            jxl_kind,
                            auto_fmt,
                            out_dim,
                            buf_bbox,
                            common: &common,
                            first_cog: first_cogs.first().map(Arc::as_ref),
                            all_assets: cur_scenes.into_iter().flatten(),
                            failed: &failed,
                            asked_array: (!native_array)
                                .then(|| array_asked(pq, last_seg.as_ref()))
                                .flatten(),
                            headers: headers.as_ref(),
                        },
                    )
                    .await
                }
            }
        })
    })
    .await;

    let (cached_tile, disp) = match cached {
        Ok((tile, disp)) => (Ok(tile), Some(disp)),
        Err(e) => (Err(e), None),
    };
    let mut resp = to_http_response_cached(engine, cached_tile, if_none_match);
    if let Some(disp) = disp {
        resp.extensions_mut()
            .insert(crate::http::finalize::RequestDiagnostics {
                cache: Some(disp),
                leader_receipt: None,
            });
    }
    attach_tile_geo_headers(&mut resp, tms, z, x, y, sc, pq);
    resp
}

pub(super) struct MosaicTileFinalizeSpec<'a, I> {
    pub ct: &'static str,
    pub fmt: OutputFormat,
    pub jxl_kind: Option<ScientificJxlKind>,
    pub auto_fmt: bool,
    pub out_dim: u32,
    pub buf_bbox: [f64; 4],
    pub common: &'a cogzilla_tiler::mosaic::render_ops::CommonNodata,
    pub first_cog: Option<&'a cogzilla_tiler::OpenedCog>,
    pub all_assets: I,
    pub failed: &'a [String],
    pub asked_array: Option<ArrayAsked>,
    pub headers: Option<&'a MosaicHeaders>,
}

pub(super) async fn finalize_mosaic_tile_output<I: Iterator<Item = String>>(
    engine: &TileEngine,
    pq: &ParsedQuery,
    raw: Bytes,
    spec: MosaicTileFinalizeSpec<'_, I>,
) -> Result<(Bytes, &'static str, TileHeaders), TilerError> {
    let mut extra_headers = TileHeaders::new();
    extra_headers.push_failed_assets(spec.failed);
    let ok_assets: Vec<String> = spec
        .all_assets
        .filter(|a| !spec.failed.contains(a))
        .collect();
    extra_headers.push_assets(&ok_assets);
    let geotiff_nodata = if ok_assets.len() == 1 && spec.failed.is_empty() {
        crate::http::ogc::resolve_geotiff_nodata(pq, spec.first_cog)
    } else {
        crate::http::ogc::resolve_mosaic_nodata(pq, spec.common)
    };
    let (data, out_ct) = finalize_route_output(
        raw,
        spec.ct,
        spec.fmt,
        spec.jxl_kind,
        spec.auto_fmt,
        spec.out_dim,
        spec.out_dim,
        spec.buf_bbox,
        3857,
        pq.jpeg_quality,
        pq.return_mask,
        geotiff_nodata.as_deref(),
        pq.geotiff_write_options(),
    )?;
    let out = mosaic_array_in_its_type(
        engine,
        spec.asked_array,
        &ok_assets,
        pq.pixel_selection,
        spec.fmt,
        out_ct,
        data,
        spec.headers,
    )
    .await?;
    Ok((out, out_ct, extra_headers))
}

pub(super) async fn handle_mosaic_statistics<B>(
    engine: &Arc<TileEngine>,
    endpoint: &MosaicEndpoint,
    method: &Method,
    pq: ParsedQuery,
    req: Request<B>,
) -> Result<Resp, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (ndjson, body_bytes) =
        crate::http::statistics::prepare_statistics_request(method, &pq, req).await?;

    let mosaic = Arc::new(endpoint.resolve(engine).await?);
    let (bounds, stats_opts, pq_shared) = (
        mosaic.effective_bounds_wgs84(),
        build_stats_options(&pq, false)?,
        Arc::new(pq.clone()),
    );

    let failed_sink = FailedAssetSink::default();
    let compute_for_mask = {
        let (eng_m, mosaic_m, opts_m, pq_m, sink_m) = (
            Arc::clone(engine),
            Arc::clone(&mosaic),
            stats_opts.clone(),
            Arc::clone(&pq_shared),
            failed_sink.clone(),
        );
        Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let (eng, mosaic_c, opts, pq_c, sink) = (
                Arc::clone(&eng_m),
                Arc::clone(&mosaic_m),
                opts_m.clone(),
                Arc::clone(&pq_m),
                sink_m.clone(),
            );
            async move {
                let (_, scenes) = if mask.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    query_scenes_wgs84(&mosaic_c, bbox, &pq_c, None).await?
                };
                if scenes.is_empty() {
                    let (json, used, failed) =
                        compute_mosaic_empty_polygon_stats(&eng, &mosaic_c, &mask, &pq_c, &opts)
                            .await?;
                    sink.extend(failed);
                    return Ok((json, used));
                }
                let (json, used, failed) = compute_mosaic_scenes_statistics_with_fold(
                    &eng,
                    &scenes,
                    bbox,
                    Some(&mask),
                    &pq_c,
                    &opts,
                )
                .await?;
                sink.extend(failed);
                Ok((json, used))
            }
        })
    };

    if pq.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let (_, scenes) = query_scenes_wgs84(&mosaic, bounds, &pq, None).await?;
        let (json, used, failed) = compute_mosaic_scenes_statistics_with_fold(
            engine,
            &scenes,
            bounds,
            None,
            &pq,
            &stats_opts,
        )
        .await?;
        return Ok(crate::http::statistics::json_stats_with_assets_resp(
            &json, &used, &failed,
        ));
    }
    crate::http::statistics::dispatch_zones_or_geojson_stats(
        engine,
        &pq,
        &body_bytes,
        pq.coord_crs.as_ref(),
        mosaic.bounds_wgs84(),
        ndjson,
        true,
        Some(&failed_sink),
        compute_for_mask,
    )
    .await
}

#[cfg(test)]
mod tests;
