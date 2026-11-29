//! Shared HTTP viewshed handlers across `/cog`, `/stac`, `/mosaicjson`, and `/mosaic` (#793):
//! - `POST /{cog,stac,mosaicjson,mosaic}/viewshed[.{png,webp,tif,npy,geojson}]`

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};

use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stats::contours::sample_cog_scalar_grid;
use crate::stats::viewshed::{
    ViewshedGridSpec, ViewshedRequest, check_cog_viewshed_block_cap, cog_contains_observer,
    execute_viewshed_and_encode, parse_viewshed_request,
};

use super::pixel_selection::Selection;
use super::{
    ParsedQuery, apply_unscale_cogs, build_band_request_for_output, data_band_count,
    expand_stac_asset_bidx, load_mosaicjson, open_query_urls, query_mosaicjson_wgs84_bbox,
    render_mosaic_bbox_composite, render_stac_bbox_opt, widest_sample_type,
};

fn viewshed_resample(pq: &ParsedQuery) -> ResampleMode {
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

pub(super) fn parse_viewshed_from_query(
    pq: &ParsedQuery,
    raw_query: &str,
    path_ext: Option<&str>,
    body_bytes: &[u8],
) -> Result<ViewshedRequest, EngineError> {
    let max_size_explicit = pq.keys.iter().any(|k| k == "max_size");
    parse_viewshed_request(
        body_bytes,
        raw_query,
        path_ext,
        pq.format_param.as_deref(),
        pq.coord_crs.as_ref(),
        pq.max_size,
        max_size_explicit,
        pq.max_size_zero,
        pq.width,
        pq.height,
    )
}

fn scalar_band_request_for_viewshed(
    pq: &ParsedQuery,
    db: u16,
    st: cogzilla_raster::SampleType,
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
            "viewshed requires a single elevation band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
        ))),
    }
}

pub(super) fn viewshed_rescale_bounds(pq: &ParsedQuery) -> Option<(f32, f32)> {
    pq.rescale.last().and_then(|r| r.as_numeric())
}

pub(super) fn viewshed_custom_cmap(
    pq: &ParsedQuery,
) -> Result<Option<cogzilla_kernel::CustomColormap>, EngineError> {
    pq.custom_colormap_json
        .as_deref()
        .map(|j| {
            cogzilla_kernel::CustomColormap::from_json_str_with_type(
                j,
                !pq.rescale.is_empty(),
                pq.colormap_type_linear,
            )
        })
        .transpose()
        .map_err(EngineError::BadRequest)
}

pub(super) type ViewshedHttpResult = (Bytes, &'static str, [f64; 4], Option<u16>);

/// `POST /cog/viewshed[.{ext}]`
pub(super) async fn handle_cog_viewshed(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    path_ext: Option<&str>,
    body_bytes: &[u8],
) -> Result<ViewshedHttpResult, EngineError> {
    let req = parse_viewshed_from_query(pq, raw_query, path_ext, body_bytes)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let mut any_contains = false;
    for cog in &cogs {
        if cog_contains_observer(engine, cog, req.obs_lon, req.obs_lat)? {
            any_contains = true;
            break;
        }
    }
    if !any_contains {
        return Err(EngineError::NotFound(
            "observer lies outside dataset bounds".into(),
        ));
    }

    let grid = ViewshedGridSpec::build(&req);
    check_cog_viewshed_block_cap(engine, &cogs, &grid)?;

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands = scalar_band_request_for_viewshed(pq, db, st, &cogs, None)?;
    let rs = viewshed_resample(pq);

    let vals_f64 = sample_cog_scalar_grid(
        engine,
        &cogs,
        grid.laea_bbox,
        &grid.laea_crs,
        grid.width as u32,
        grid.height as u32,
        &bands,
        rs,
        pq.nodata,
        pq.unscale,
    )
    .await?;
    let dem: Vec<f32> = vals_f64.into_iter().map(|v| v as f32).collect();
    let custom_cmap = viewshed_custom_cmap(pq)?;
    execute_viewshed_and_encode(
        engine,
        &dem,
        &req,
        &grid,
        pq.dst_crs.as_ref(),
        pq.colormap,
        pq.colormap_explicit,
        custom_cmap.as_ref(),
        viewshed_rescale_bounds(pq),
        pq.webp_quality,
        pq.return_mask,
    )
}

/// `POST /stac/viewshed[.{ext}]`
pub(super) async fn handle_stac_viewshed(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    pq: &ParsedQuery,
    raw_query: &str,
    path_ext: Option<&str>,
    body_bytes: &[u8],
) -> Result<ViewshedHttpResult, EngineError> {
    let req = parse_viewshed_from_query(pq, raw_query, path_ext, body_bytes)?;
    let item = stac_source.load(engine).await?;
    let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
        engine,
        &item,
        &pq.assets,
        pq.expr_raw.as_deref(),
        pq.nodata,
    )
    .await?;
    let mut pq_stac = pq.clone();
    let (cogs, slot_bands) =
        expand_stac_asset_bidx(&mut pq_stac, &names, cogs, rewritten_expr, true)?;

    let mut any_contains = false;
    for cog in &cogs {
        if cog_contains_observer(engine, cog, req.obs_lon, req.obs_lat)? {
            any_contains = true;
            break;
        }
    }
    if !any_contains {
        return Err(EngineError::NotFound(
            "observer lies outside STAC asset bounds".into(),
        ));
    }

    let grid = ViewshedGridSpec::build(&req);
    check_cog_viewshed_block_cap(engine, &cogs, &grid)?;

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands =
        scalar_band_request_for_viewshed(&pq_stac, db, st, &cogs, slot_bands.as_deref())?;
    let rs = viewshed_resample(&pq_stac);

    let raw = render_stac_bbox_opt(
        engine,
        &cogs,
        slot_bands.as_deref(),
        grid.laea_bbox,
        &grid.laea_crs,
        false,
        grid.width as u32,
        grid.height as u32,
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

    let expected = grid.width * grid.height;
    if raw.len() != expected * 4 {
        return Err(EngineError::BadRequest(format!(
            "unexpected STAC scalar viewshed byte length {}",
            raw.len()
        )));
    }
    let dem: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let custom_cmap = viewshed_custom_cmap(&pq_stac)?;
    execute_viewshed_and_encode(
        engine,
        &dem,
        &req,
        &grid,
        pq_stac.dst_crs.as_ref(),
        pq_stac.colormap,
        pq_stac.colormap_explicit,
        custom_cmap.as_ref(),
        viewshed_rescale_bounds(&pq_stac),
        pq_stac.webp_quality,
        pq_stac.return_mask,
    )
}

/// `POST /mosaicjson/viewshed[.{ext}]`
pub(super) async fn handle_mosaicjson_viewshed(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    path_ext: Option<&str>,
    body_bytes: &[u8],
) -> Result<(ViewshedHttpResult, Vec<String>), EngineError> {
    let req = parse_viewshed_from_query(pq, raw_query, path_ext, body_bytes)?;
    let u = pq
        .urls
        .first()
        .cloned()
        .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let mj = load_mosaicjson(engine, &u).await?;
    let obs_urls = query_mosaicjson_wgs84_bbox(
        &mj,
        [req.obs_lon, req.obs_lat, req.obs_lon, req.obs_lat],
    );
    if obs_urls.is_empty() {
        return Err(EngineError::NotFound(
            "observer lies outside MosaicJSON bounds".into(),
        ));
    }

    let grid = ViewshedGridSpec::build(&req);
    let urls = query_mosaicjson_wgs84_bbox(&mj, grid.wgs84_circle_bbox);
    if urls.is_empty() {
        return Err(EngineError::NotFound(
            "observer lies outside MosaicJSON bounds".into(),
        ));
    }

    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    if pq_scalar.pixel_selection == Selection::Count {
        return Err(EngineError::BadRequest(
            "pixel_selection=count is not supported on viewshed".into(),
        ));
    }
    let (raw, used) = render_mosaic_bbox_composite(
        engine,
        &urls,
        grid.laea_bbox,
        &grid.laea_crs,
        grid.width as u32,
        grid.height as u32,
        None,
        &pq_scalar,
        OutputFormat::RawF32,
        "application/octet-stream",
        0,
    )
    .await?;

    let expected = grid.width * grid.height;
    if raw.len() != expected * 4 {
        return Err(EngineError::BadRequest(format!(
            "mosaic viewshed requires single-band scalar elevation (got {} bytes for {expected} pixels; pass ?bidx=1 or ?expression=)",
            raw.len()
        )));
    }
    let dem: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let custom_cmap = viewshed_custom_cmap(pq)?;
    let res = execute_viewshed_and_encode(
        engine,
        &dem,
        &req,
        &grid,
        pq.dst_crs.as_ref(),
        pq.colormap,
        pq.colormap_explicit,
        custom_cmap.as_ref(),
        viewshed_rescale_bounds(pq),
        pq.webp_quality,
        pq.return_mask,
    )?;
    Ok((res, used))
}

/// `POST /mosaic/viewshed[.{ext}]` (multi-URL COG mosaic)
pub(super) async fn handle_mosaic_viewshed(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    path_ext: Option<&str>,
    body_bytes: &[u8],
) -> Result<(ViewshedHttpResult, Vec<String>), EngineError> {
    if pq.urls.is_empty() {
        return Err(EngineError::BadRequest(
            "missing required ?url= parameter(s) for /mosaic/viewshed".into(),
        ));
    }
    let req = parse_viewshed_from_query(pq, raw_query, path_ext, body_bytes)?;
    let grid = ViewshedGridSpec::build(&req);
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let (raw, used) = render_mosaic_bbox_composite(
        engine,
        &pq.urls,
        grid.laea_bbox,
        &grid.laea_crs,
        grid.width as u32,
        grid.height as u32,
        None,
        &pq_scalar,
        OutputFormat::RawF32,
        "application/octet-stream",
        0,
    )
    .await?;
    let expected = grid.width * grid.height;
    if raw.len() != expected * 4 {
        return Err(EngineError::BadRequest(format!(
            "mosaic viewshed requires single-band scalar elevation (got {} bytes)",
            raw.len()
        )));
    }
    let dem: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let custom_cmap = viewshed_custom_cmap(pq)?;
    let res = execute_viewshed_and_encode(
        engine,
        &dem,
        &req,
        &grid,
        pq.dst_crs.as_ref(),
        pq.colormap,
        pq.colormap_explicit,
        custom_cmap.as_ref(),
        viewshed_rescale_bounds(pq),
        pq.webp_quality,
        pq.return_mask,
    )?;
    Ok((res, used))
}
