//! STAC format-polymorphic Zarr bridge (#715, #855).
//!
//! Preserves the `pub(crate)` forwarding signatures used by `crate::stac` and `crate::http::stac`
//! while delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};

use super::server_zarr_caches;

/// Opened Zarr variable handle reusable across `/stac/*` format-polymorphic routes (#715, #855).
pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_io::CogStore>>;

/// Open a STAC Zarr asset via the shared `ZarrCaches` & `CogStore` pipeline (#715, #855).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_io::CogStore>,
    href: &str,
    variable_hint: Option<&str>,
    group_hint: Option<&str>,
    sel: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    cube_vars_hint: Option<&[String]>,
    require_pinned: bool,
) -> Result<Arc<OpenedZarrAsset>, EngineError> {
    Box::pin(cogzilla_tiler::zarr::open_zarr_asset(
        io,
        server_zarr_caches(),
        href,
        variable_hint,
        group_hint,
        sel,
        bidx_0based,
        decode_times,
        cube_vars_hint,
        require_pinned,
    ))
    .await
    .map_err(Into::into)
}

/// Build `/stac/info` metadata JSON matching `/zarr/info` for a Zarr STAC asset.
pub(crate) fn build_zarr_asset_info_value(z: &OpenedZarrAsset) -> Value {
    cogzilla_tiler::zarr::build_zarr_asset_info_value(z)
}

pub(crate) fn zarr_zoom_range(tms: &cogzilla_tms::TmsDef, z: &OpenedZarrAsset) -> (u8, u8) {
    cogzilla_tiler::zarr::zarr_zoom_range(tms, z)
}

pub(crate) fn zarr_asset_covers_bbox(
    z: &OpenedZarrAsset,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    cogzilla_tiler::zarr::zarr_asset_covers_bbox(z, dst_crs, dst_bounds)
}

/// Sample an `OpenedZarrAsset` into an `(out_w * out_h)` `f32` plane over `(dst_bounds, dst_crs)`
/// for multi-asset STAC compositing & band math.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn sample_zarr_plane(
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    native_preview: bool,
) -> Result<Vec<f32>, EngineError> {
    Box::pin(cogzilla_tiler::zarr::sample_zarr_plane(
        z,
        dst_bounds,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        resample,
        nodata_override,
        unscale,
        native_preview,
    ))
    .await
    .map_err(Into::into)
}

/// Footprint validity check for an `OpenedZarrAsset` without fetching chunks.
pub(crate) fn sample_zarr_footprint(
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
) -> Vec<bool> {
    cogzilla_tiler::zarr::sample_zarr_footprint(z, dst_bounds, dst_crs, out_w, out_h, poly_mask)
}

/// Exact single-point query against an `OpenedZarrAsset`, returning `{coordinates, values, band_names}`.
pub(crate) async fn query_zarr_point_value(
    z: &OpenedZarrAsset,
    lon: f64,
    lat: f64,
    orig_x: f64,
    orig_y: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<Value, EngineError> {
    let pt = Box::pin(cogzilla_tiler::zarr::query_zarr_point_value(
        z,
        lon,
        lat,
        orig_x,
        orig_y,
        unscale,
        nodata_override,
    ))
    .await?;
    Ok(json!({
        "coordinates": pt.coordinates,
        "values": pt.values,
        "band_names": pt.band_names,
    }))
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for a Zarr STAC asset.
pub(crate) async fn compute_zarr_asset_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, EngineError> {
    Box::pin(cogzilla_tiler::zarr::compute_zarr_asset_stats_json(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        z,
        max_size,
        unscale,
        nodata_override,
        opts,
    ))
    .await
    .map_err(Into::into)
}

/// Exact analytical coverage-weighted zonal statistics on a single Zarr STAC asset.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_zarr_polygon_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    mask: &crate::stats::PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, EngineError> {
    Box::pin(cogzilla_tiler::zarr::compute_zarr_polygon_stats(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        z,
        mask,
        area_weighted,
        unscale,
        nodata_override,
        opts,
    ))
    .await
    .map_err(Into::into)
}
