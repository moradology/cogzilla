//! Thin point, batch-points, and profile HTTP handlers for multi-window mosaics.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::SceneCatalog;
use cogzilla_tiler::mosaic::bitemporal_points::{
    discretize_temporal_profile_native, query_temporal_mosaic_point_native,
    sample_temporal_mosaic_matrix_native,
};
use cogzilla_tiler::profile::{normalize_profile_parts, parse_profile_body, parse_profile_params};

use crate::engine::{EngineError, TileEngine};
use cogzilla_tiler::point_batch::normalize_batch_coords;

use super::super::analytics::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    parse_points_body,
};
use super::super::{ParsedQuery, coord_to_lonlat, lonlat_deg_to_mercator, parse_point_coord};
use super::parse_window_specs;

pub(super) async fn handle_temporal_mosaic_point(
    engine: &TileEngine,
    catalog: &dyn SceneCatalog,
    coord: &str,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic point requires ?expression=".into())
    })?;
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(EngineError::BadRequest("expected /point/{lon},{lat}".into()));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    let (mx, my) = if pq.coord_crs_3857 { (x, y) } else { lonlat_deg_to_mercator(lon, lat) };
    let (body, used) = query_temporal_mosaic_point_native(
        &engine.tiler, catalog, &windows, expr_raw, (x, y), (lon, lat), (mx, my),
        &pq.bidx, pq.unscale, pq.nodata, pq.quality_expr.as_deref(),
    )
    .await?;
    Ok((Bytes::from(body.to_string()), "application/json", used))
}

pub(super) async fn handle_temporal_mosaic_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let cfg = crate::config::Config::global();
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let (mat, rewritten, used) = sample_temporal_mosaic_matrix_native(
        &engine.tiler, catalog, &windows, expr_raw, &lonlat_pts, &pq.bidx,
        pq.resample, pq.unscale, pq.nodata, pq.quality_expr.as_deref(), cfg.max_batch_blocks, None,
    )
    .await?;
    let matrix = apply_batch_expression(mat, Some(&rewritten))?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json", used))
}

pub(super) async fn handle_temporal_mosaic_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    catalog: &dyn SceneCatalog,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str, Vec<String>), EngineError> {
    let windows = parse_window_specs(pq)?;
    let expr_raw = pq.expr_raw.as_deref().ok_or_else(|| {
        EngineError::BadRequest("dual-window mosaic batch sampling requires ?expression=".into())
    })?;
    let resample_explicit = pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;
    let (prof, ds_m) = discretize_temporal_profile_native(
        &engine.tiler, catalog, &windows[0], &norm_parts, is_multi, params.sampling,
    )
    .await?;
    let cfg = crate::config::Config::global();
    let (mat, rewritten, used) = sample_temporal_mosaic_matrix_native(
        &engine.tiler, catalog, &windows, expr_raw, &prof.lonlat_pts, &pq.bidx,
        params.resample, pq.unscale, pq.nodata, pq.quality_expr.as_deref(), cfg.max_batch_blocks, ds_m,
    )
    .await?;
    let matrix = apply_batch_expression(mat, Some(&rewritten))?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json", used))
}
