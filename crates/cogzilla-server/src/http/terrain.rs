//! Shared HTTP handlers for Cesium Quantized-Mesh 1.0 `.terrain` tiles and `layer.json`
//! discovery across `/cog`, `/stac`, `/zarr`, `/pmtiles`, `/mosaicjson`, and `/mosaic` (#790).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::{
    DEFAULT_MESH_GRID_SIZE, MeshTileParams, QUANTIZED_MESH_CONTENT_TYPE, SampleType,
};

use crate::catalog::SceneCatalog;
use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stats::contours::{expanded_corner_bbox, sample_cog_scalar_grid};
use crate::stats::quantized_mesh::{
    DEFAULT_TERRAIN_CELLS, TerrainScheme, accept_requests_octvertexnormals, build_layer_json,
    build_quantized_mesh_from_grid, default_mesh_error_for_zoom, filter_layer_json_query,
    resolve_terrain_tile_y,
};

use super::{
    ParsedQuery, apply_unscale_cogs, bbox_to_wgs84, build_band_request_for_output,
    data_band_count, expand_stac_asset_bidx, load_mosaicjson, open_query_urls, query_key,
    query_mosaicjson_wgs84_bbox, render_mosaic_bbox_composite, render_stac_bbox_opt,
    resolve_zoom_range, tile_intersects_cog, widest_sample_type, wgs84_bboxes_intersect,
};

/// Check whether the tile request asks for Quantized-Mesh `.terrain` output.
#[inline]
pub(super) fn is_terrain_tile_request(ext: Option<&str>, format_param: Option<&str>) -> bool {
    ext == Some("terrain")
        || (ext.is_none()
            && format_param.is_some_and(|f| f.eq_ignore_ascii_case("terrain")))
}

/// Validate query parameters specific to `.terrain` / `layer.json` requests.
pub(super) fn validate_terrain_params(pq: &ParsedQuery) -> Result<(), EngineError> {
    if let Some(msg) = pq.terrain_error.as_deref() {
        return Err(EngineError::BadRequest(msg.to_string()));
    }
    Ok(())
}

/// Resolve [`MeshTileParams`] and [`TerrainScheme`] for a `.terrain` tile request.
pub(super) fn terrain_tile_params(
    pq: &ParsedQuery,
    z: u8,
    accept: Option<&str>,
) -> Result<(MeshTileParams, TerrainScheme), EngineError> {
    validate_terrain_params(pq)?;
    let max_error = pq
        .terrain_mesh_error
        .unwrap_or_else(|| default_mesh_error_for_zoom(z));
    let include_oct_normals = pq.terrain_oct_normals || accept_requests_octvertexnormals(accept);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Xyz);
    Ok((
        MeshTileParams {
            max_error,
            nodata_height: pq.terrain_nodata_height,
            include_oct_normals,
        },
        scheme,
    ))
}

/// Cache key distinguishing `Accept`-negotiated `octvertexnormals` variants and store validators.
pub(super) fn terrain_cache_key(
    path: &str,
    raw_query: &str,
    include_oct_normals: bool,
    validator: Option<&str>,
) -> String {
    let oct = u8::from(include_oct_normals);
    match validator {
        Some(v) => format!("{path}?{raw_query}#oct={oct}#{v}"),
        None => format!("{path}?{raw_query}#oct={oct}"),
    }
}

#[inline]
pub(super) fn terrain_resample(pq: &ParsedQuery) -> ResampleMode {
    if pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"))
    {
        pq.resample
    } else {
        ResampleMode::Bilinear
    }
}

pub(super) fn scalar_band_request_for_terrain(
    pq: &ParsedQuery,
    db: u16,
    st: SampleType,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<BandRequest, EngineError> {
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let mut bands = build_band_request_for_output(
        &pq_scalar,
        db,
        st,
        OutputFormat::RawF32,
        "application/octet-stream",
    )?;
    if pq.unscale {
        apply_unscale_cogs(&mut bands, cogs, slot_bands);
    }
    match &bands {
        BandRequest::Single { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::CustomExpr { .. } => Ok(bands),
        other => Err(EngineError::BadRequest(format!(
            "terrain mesh requires a single elevation band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
        ))),
    }
}

/// Convert raw little-endian `f32` bytes (`grid_size * grid_size * 4` bytes) into a `.terrain`
/// Quantized-Mesh 1.0 buffer, returning `Err(EngineError::NoContent)` when all elevations are non-finite.
pub(super) fn encode_terrain_from_raw_f32(
    raw_f32: &[u8],
    grid_size: usize,
    tile_bounds: [f64; 4],
    tile_crs: &CrsModel,
    params: MeshTileParams,
) -> Result<(Bytes, &'static str), EngineError> {
    let expected_bytes = grid_size * grid_size * 4;
    if raw_f32.len() != expected_bytes {
        return Err(EngineError::BadRequest(format!(
            "unexpected scalar terrain byte length {} (expected {expected_bytes})",
            raw_f32.len()
        )));
    }
    let values: Vec<f64> = raw_f32
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
        .collect();
    let Some(bytes) =
        build_quantized_mesh_from_grid(&values, grid_size, tile_bounds, tile_crs, params)?
    else {
        return Err(EngineError::NoContent);
    };
    Ok((Bytes::from(bytes), QUANTIZED_MESH_CONTENT_TYPE))
}

fn resolve_tile_for_terrain(
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
    scheme: TerrainScheme,
) -> Result<(&'static crate::tms::TmsDef, u32, [f64; 4], CrsModel), EngineError> {
    if z > 30 {
        return Err(EngineError::BadRequest(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let y_ogc = resolve_terrain_tile_y(tms_def, z, y_req, scheme).ok_or_else(|| {
        EngineError::NotFound(format!(
            "tile {tms}/{z}/{x}/{y_req} out of range for scheme={}",
            scheme.as_str()
        ))
    })?;
    let tb = tms_def
        .tile_bounds(z, x, y_ogc, 0.0, DEFAULT_TERRAIN_CELLS)
        .ok_or_else(|| {
            EngineError::NotFound(format!(
                "tile {tms}/{z}/{x}/{y_req} out of range"
            ))
        })?;
    let tms_crs = tms_def.crs_model()?;
    Ok((tms_def, y_ogc, tb, tms_crs))
}

/// `GET /cog/tiles/{tms}/{z}/{x}/{y}.terrain`
pub(super) async fn handle_cog_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    accept: Option<&str>,
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, scheme) = terrain_tile_params(pq, z, accept)?;
    let (_, y_ogc, tb, tms_crs) = resolve_tile_for_terrain(tms, z, x, y_req, scheme)?;

    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let coord_ogc = TileCoord { z, x, y: y_ogc };
    let mut any_intersects = false;
    for c in &cogs {
        if tile_intersects_cog(engine, c, tms, coord_ogc, 0.0, DEFAULT_TERRAIN_CELLS)? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        return Err(EngineError::NotFound("tile is outside COG bounds".into()));
    }

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands = scalar_band_request_for_terrain(pq, db, st, &cogs, None)?;
    let rs = terrain_resample(pq);

    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, DEFAULT_TERRAIN_CELLS);
    let values = sample_cog_scalar_grid(
        engine,
        &cogs,
        expanded_bbox,
        &tms_crs,
        n_plus_1,
        n_plus_1,
        &bands,
        rs,
        pq.nodata,
        pq.unscale,
    )
    .await?;

    let Some(bytes) = build_quantized_mesh_from_grid(
        &values,
        DEFAULT_MESH_GRID_SIZE,
        tb,
        &tms_crs,
        params,
    )?
    else {
        return Err(EngineError::NoContent);
    };
    Ok((Bytes::from(bytes), QUANTIZED_MESH_CONTENT_TYPE))
}

/// `GET /cog/[{tms}/]layer.json`
pub(super) async fn handle_cog_layer_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    validate_terrain_params(pq)?;
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let crs = engine.get_or_build_crs(&cogs[0])?;
    let full = cogs[0].index.full_res();
    let bounds = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
    let coarsest = cogs[0].index.ifds.last().unwrap();
    let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
        .max(full.height as f64 / coarsest.height.max(1) as f64);
    let (dmin, dmax) = tms_def.zoom_range_for_cog(&crs, &full.pixel_to_crs, full.width, full.height, ov_factor);
    let (minzoom, maxzoom) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Tms);
    let filtered = filter_layer_json_query(raw_query, |k| query_key(k).into_owned());
    let doc = build_layer_json(
        host,
        "cog",
        &cogs[0].uri,
        tms_def,
        bounds,
        minzoom,
        maxzoom,
        scheme,
        0,
        &filtered,
    );
    Ok((Bytes::from(doc.to_string()), "application/json"))
}

/// `GET /stac/tiles/{tms}/{z}/{x}/{y}.terrain`
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_stac_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    accept: Option<&str>,
    stac_source: crate::stac::StacSource,
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, scheme) = terrain_tile_params(pq, z, accept)?;
    let (_, y_ogc, tb, tms_crs) = resolve_tile_for_terrain(tms, z, x, y_req, scheme)?;

    let item = stac_source.load(engine).await?;
    let (names, cogs, rewritten_expr) =
        crate::stac::resolve_stac_assets(engine, &item, &pq.assets, pq.expr_raw.as_deref(), pq.nodata)
            .await?;
    let mut pq_stac = pq.clone();
    let (cogs, slot_bands) =
        expand_stac_asset_bidx(&mut pq_stac, &names, cogs, rewritten_expr, true)?;

    let coord_ogc = TileCoord { z, x, y: y_ogc };
    let mut any_intersects = false;
    for c in &cogs {
        if tile_intersects_cog(engine, c, tms, coord_ogc, 0.0, DEFAULT_TERRAIN_CELLS)? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        return Err(EngineError::NotFound("tile is outside STAC asset bounds".into()));
    }

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands = scalar_band_request_for_terrain(&pq_stac, db, st, &cogs, slot_bands.as_deref())?;
    let rs = terrain_resample(&pq_stac);

    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, DEFAULT_TERRAIN_CELLS);
    let raw = render_stac_bbox_opt(
        engine,
        &cogs,
        slot_bands.as_deref(),
        expanded_bbox,
        &tms_crs,
        false,
        n_plus_1,
        n_plus_1,
        None,
        &bands,
        rs,
        OutputFormat::RawF32,
        pq_stac.nodata,
        None,
        None,
        true,
        pq_stac.unscale,
    )
    .await?;

    encode_terrain_from_raw_f32(&raw, n_plus_1 as usize, tb, &tms_crs, params)
}

/// `GET /stac/[{tms}/]layer.json`
pub(super) async fn handle_stac_layer_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    stac_prefix: &str,
    stac_source: crate::stac::StacSource,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    validate_terrain_params(pq)?;
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let item = stac_source.load(engine).await?;
    let (_, resolved, _) =
        super::stac::resolve_stac_poly(engine, &item, pq, pq.expr_raw.as_deref(), None, false)
            .await?;
    let first = &resolved.as_polymorphic()[0];
    let (bounds, dmin, dmax) = match first {
        crate::stac::StacRasterAsset::Cog(cog) => {
            let crs = engine.get_or_build_crs(cog)?;
            let full = cog.index.full_res();
            let b = item.bbox.unwrap_or_else(|| {
                crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height)
            });
            let coarsest = cog.index.ifds.last().unwrap();
            let ov = (full.width as f64 / coarsest.width.max(1) as f64)
                .max(full.height as f64 / coarsest.height.max(1) as f64);
            let (mn, mx) = tms_def.zoom_range_for_cog(&crs, &full.pixel_to_crs, full.width, full.height, ov);
            (b, mn, mx)
        }
        crate::stac::StacRasterAsset::Zarr(z) => {
            let (mn, mx) = super::zarr::zarr_zoom_range(tms_def, z);
            (item.bbox.unwrap_or(z.wgs84_bounds), mn, mx)
        }
    };
    let (minzoom, maxzoom) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Tms);
    let filtered = filter_layer_json_query(raw_query, |k| query_key(k).into_owned());
    let doc = build_layer_json(
        host,
        stac_prefix,
        &item.id,
        tms_def,
        bounds,
        minzoom,
        maxzoom,
        scheme,
        0,
        &filtered,
    );
    Ok((Bytes::from(doc.to_string()), "application/json"))
}

fn mosaic_terrain_pq(pq: &ParsedQuery) -> ParsedQuery {
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    if !pq_scalar
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"))
    {
        pq_scalar.resample = ResampleMode::Bilinear;
    }
    pq_scalar
}

/// `GET /mosaicjson/tiles/[{tms}/]{z}/{x}/{y}.terrain`
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_mosaicjson_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    accept: Option<&str>,
    mj_url: Option<&str>,
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, scheme) = terrain_tile_params(pq, z, accept)?;
    let (tms_def, _y_ogc, tb, tms_crs) = resolve_tile_for_terrain(tms, z, x, y_req, scheme)?;
    let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let mj = load_mosaicjson(engine, u).await?;

    let wgs = bbox_to_wgs84(tb, Some(&tms_crs))?;
    let urls = if tms_def.id == "WebMercatorQuad" {
        mj.query_bbox_3857(tb[0], tb[1], tb[2], tb[3])
    } else {
        query_mosaicjson_wgs84_bbox(&mj, wgs)
    };
    if urls.is_empty() {
        if !wgs84_bboxes_intersect(wgs, mj.bounds) {
            return Err(EngineError::NotFound(format!(
                "Tile {tms}/{z}/{x}/{y_req} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
                mj.bounds[0], mj.bounds[1], mj.bounds[2], mj.bounds[3]
            )));
        }
        return Err(EngineError::NoContent);
    }

    let pq_scalar = mosaic_terrain_pq(pq);
    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, DEFAULT_TERRAIN_CELLS);
    let (raw, _used) = render_mosaic_bbox_composite(
        engine,
        &urls,
        expanded_bbox,
        &tms_crs,
        n_plus_1,
        n_plus_1,
        None,
        &pq_scalar,
        OutputFormat::RawF32,
        "application/octet-stream",
        tms_def.epsg,
    )
    .await?;

    encode_terrain_from_raw_f32(&raw, n_plus_1 as usize, tb, &tms_crs, params)
}

/// `GET /mosaicjson/[{tms}/]layer.json`
pub(super) async fn handle_mosaicjson_layer_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    mj_url: Option<&str>,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    validate_terrain_params(pq)?;
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let u = mj_url.ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let mj = load_mosaicjson(engine, u).await?;
    let (minzoom, maxzoom) = resolve_zoom_range(mj.minzoom, mj.maxzoom, pq.minzoom, pq.maxzoom);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Tms);
    let filtered = filter_layer_json_query(raw_query, |k| query_key(k).into_owned());
    let doc = build_layer_json(
        host,
        "mosaicjson",
        u,
        tms_def,
        mj.bounds,
        minzoom,
        maxzoom,
        scheme,
        0,
        &filtered,
    );
    Ok((Bytes::from(doc.to_string()), "application/json"))
}

/// `GET /mosaic/tiles/[{tms}/]{z}/{x}/{y}.terrain?url=...`
pub(super) async fn handle_dynamic_mosaic_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    accept: Option<&str>,
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, scheme) = terrain_tile_params(pq, z, accept)?;
    let (tms_def, _y_ogc, tb, tms_crs) = resolve_tile_for_terrain(tms, z, x, y_req, scheme)?;
    if pq.urls.is_empty() {
        return Err(EngineError::BadRequest(
            "missing required ?url= parameter(s) for /mosaic/tiles".into(),
        ));
    }
    if pq.urls.len() > 16 {
        return Err(EngineError::BadRequest(format!(
            "too many ?url= parameters ({}; max 16)",
            pq.urls.len()
        )));
    }
    let pq_scalar = mosaic_terrain_pq(pq);
    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, DEFAULT_TERRAIN_CELLS);
    let (raw, _used) = render_mosaic_bbox_composite(
        engine,
        &pq.urls,
        expanded_bbox,
        &tms_crs,
        n_plus_1,
        n_plus_1,
        None,
        &pq_scalar,
        OutputFormat::RawF32,
        "application/octet-stream",
        tms_def.epsg,
    )
    .await?;

    encode_terrain_from_raw_f32(&raw, n_plus_1 as usize, tb, &tms_crs, params)
}

/// `GET /mosaic/[{tms}/]layer.json?url=...`
pub(super) async fn handle_dynamic_mosaic_layer_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    validate_terrain_params(pq)?;
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let cogs = open_query_urls(engine, &pq.urls, None).await?;
    let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for cog in &cogs {
        let crs = engine.get_or_build_crs(cog)?;
        let full = cog.index.full_res();
        let b = crs.wgs84_bounds(&full.pixel_to_crs, full.gcp_poly.as_deref(), full.width, full.height);
        bounds[0] = bounds[0].min(b[0]);
        bounds[1] = bounds[1].min(b[1]);
        bounds[2] = bounds[2].max(b[2]);
        bounds[3] = bounds[3].max(b[3]);
    }
    let crs0 = engine.get_or_build_crs(&cogs[0])?;
    let full0 = cogs[0].index.full_res();
    let coarsest0 = cogs[0].index.ifds.last().unwrap();
    let ov0 = (full0.width as f64 / coarsest0.width.max(1) as f64)
        .max(full0.height as f64 / coarsest0.height.max(1) as f64);
    let (dmin, dmax) = tms_def.zoom_range_for_cog(&crs0, &full0.pixel_to_crs, full0.width, full0.height, ov0);
    let (minzoom, maxzoom) = resolve_zoom_range(dmin, dmax, pq.minzoom, pq.maxzoom);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Tms);
    let filtered = filter_layer_json_query(raw_query, |k| query_key(k).into_owned());
    let doc = build_layer_json(
        host,
        "mosaic",
        "mosaic",
        tms_def,
        bounds,
        minzoom,
        maxzoom,
        scheme,
        0,
        &filtered,
    );
    Ok((Bytes::from(doc.to_string()), "application/json"))
}

/// `GET /mosaic/{name}/tiles/[{tms}/]{z}/{x}/{y}.terrain`
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_catalog_mosaic_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    accept: Option<&str>,
    catalog: Arc<dyn SceneCatalog>,
    tms: &str,
    z: u8,
    x: u32,
    y_req: u32,
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, scheme) = terrain_tile_params(pq, z, accept)?;
    let (tms_def, _y_ogc, tb, tms_crs) = resolve_tile_for_terrain(tms, z, x, y_req, scheme)?;
    let bbox_3857 = if tms_def.id == "WebMercatorQuad" {
        tb
    } else {
        let wgs = bbox_to_wgs84(tb, Some(&tms_crs))?;
        crate::catalog::wgs84_bbox_to_3857(wgs)
    };
    let grid = cogzilla_raster::coverage::SampleGrid::for_image(
        DEFAULT_MESH_GRID_SIZE as u32,
        DEFAULT_MESH_GRID_SIZE as u32,
        true,
    );
    let urls = catalog
        .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], grid)
        .await?;
    if urls.is_empty() {
        return Err(EngineError::NoContent);
    }

    let pq_scalar = mosaic_terrain_pq(pq);
    let (expanded_bbox, n_plus_1) = expanded_corner_bbox(tb, DEFAULT_TERRAIN_CELLS);
    let (raw, _used) = render_mosaic_bbox_composite(
        engine,
        &urls,
        expanded_bbox,
        &tms_crs,
        n_plus_1,
        n_plus_1,
        None,
        &pq_scalar,
        OutputFormat::RawF32,
        "application/octet-stream",
        tms_def.epsg,
    )
    .await?;

    encode_terrain_from_raw_f32(&raw, n_plus_1 as usize, tb, &tms_crs, params)
}

/// `GET /mosaic/{name}/[{tms}/]layer.json`
pub(super) async fn handle_catalog_mosaic_layer_json(
    pq: &ParsedQuery,
    host: &str,
    cat_name: &str,
    catalog: &Arc<dyn SceneCatalog>,
    tms: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), EngineError> {
    validate_terrain_params(pq)?;
    let tms_def = crate::tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let bounds = catalog
        .bounds_wgs84()
        .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let (minzoom, maxzoom) = resolve_zoom_range(0, 18, pq.minzoom, pq.maxzoom);
    let scheme = pq.terrain_scheme.unwrap_or(TerrainScheme::Tms);
    let filtered = filter_layer_json_query(raw_query, |k| query_key(k).into_owned());
    let prefix = format!("mosaic/{cat_name}");
    let doc = build_layer_json(
        host,
        &prefix,
        cat_name,
        tms_def,
        bounds,
        minzoom,
        maxzoom,
        scheme,
        0,
        &filtered,
    );
    Ok((Bytes::from(doc.to_string()), "application/json"))
}
