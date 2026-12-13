//! Thin point, batch-points, and profile HTTP handlers for multi-window mosaics.

use std::sync::Arc;

use crate::api::parsing::{parse_profile_body, parse_profile_params};
use bytes::Bytes;
use cogzilla_tiler::SceneCatalog;
use cogzilla_tiler::mosaic::bitemporal_points::{
    discretize_temporal_profile_native, query_temporal_mosaic_point_native,
    sample_temporal_mosaic_matrix_native,
};
use cogzilla_tiler::point_batch::normalize_batch_coords;
use cogzilla_tiler::profile::normalize_profile_parts;

use crate::engine::TileEngine;
use cogzilla_tiler::TilerError;

use super::super::analytics::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    parse_points_body,
};
use super::parse_window_specs;
use crate::http::geo::coord_to_lonlat;
use crate::http::parsing::parse_point_coord;
use crate::http::query::ParsedQuery;
use crate::http::responses::MosaicResponseMeta;
use cogzilla_tiler::lonlat_deg_to_mercator;

pub(super) async fn handle_temporal_mosaic_point(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    coord: &str,
    pq: &ParsedQuery,
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        TilerError::BadRequest("dual-window mosaic point requires ?expression=".into())
    })?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(TilerError::BadRequest("expected /point/{lon},{lat}".into()));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let (mx, my) = if pq.coord_crs_3857 {
        (x, y)
    } else {
        lonlat_deg_to_mercator(lon, lat)
    };
    let (body, used, failed) = query_temporal_mosaic_point_native(
        &engine.tiler,
        catalog,
        &windows,
        &pq.assets,
        expr_raw,
        (x, y),
        (lon, lat),
        (mx, my),
        &pq.bidx,
        pq.unscale,
        pq.nodata,
        pq.quality_expr.as_deref(),
    )
    .await?;
    (meta.x_assets, meta.failed_assets) = (used, failed);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

pub(super) async fn handle_temporal_mosaic_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    body_bytes: &[u8],
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        TilerError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let lonlat_pts = normalize_batch_coords(
        &raw_coords,
        pq.coord_crs.as_ref().or(body_crs.as_ref()),
        cfg.max_batch_points,
    )?;
    let (mat, rewritten, used, failed) = sample_temporal_mosaic_matrix_native(
        &engine.tiler,
        catalog,
        &windows,
        &pq.assets,
        expr_raw,
        &lonlat_pts,
        &pq.bidx,
        pq.resample,
        pq.unscale,
        pq.nodata,
        pq.quality_expr.as_deref(),
        cfg.max_batch_blocks,
        None,
    )
    .await?;
    let body =
        build_points_response_json(&raw_coords, &apply_batch_expression(mat, Some(&rewritten))?);
    (meta.x_assets, meta.failed_assets) = (used, failed);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

pub(super) async fn handle_temporal_mosaic_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    raw_query: &str,
    body_bytes: &[u8],
    meta: &mut MosaicResponseMeta,
) -> Result<(Bytes, &'static str), TilerError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        TilerError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let resample_explicit = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let norm_parts =
        normalize_profile_parts(&raw_parts, pq.coord_crs.as_ref().or(body_crs.as_ref()))?;
    let (prof, ds_m) = discretize_temporal_profile_native(
        &engine.tiler,
        catalog,
        &windows[0],
        &pq.assets,
        &norm_parts,
        is_multi,
        params.sampling,
    )
    .await?;
    let cfg = crate::config::Config::global();
    let (mat, rewritten, used, failed) = sample_temporal_mosaic_matrix_native(
        &engine.tiler,
        catalog,
        &windows,
        &pq.assets,
        expr_raw,
        &prof.lonlat_pts,
        &pq.bidx,
        params.resample,
        pq.unscale,
        pq.nodata,
        pq.quality_expr.as_deref(),
        cfg.max_batch_blocks,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &apply_batch_expression(mat, Some(&rewritten))?)?;
    (meta.x_assets, meta.failed_assets) = (used, failed);
    Ok((Bytes::from(body.to_string()), "application/json"))
}
