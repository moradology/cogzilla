//! Transitional server stats facade delegating to [`cogzilla_tiler`] (#854).

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;

pub use cogzilla_tiler::encode::{encode_auto_image, encode_rgba_output, encode_rgba_output_colour};

use crate::engine::{EngineError, TileEngine};
pub mod auto_rescale;
pub mod histogram;
pub use self::auto_rescale::AutoRescaleCache;
pub use self::histogram::HistDtype;

mod band_stats;
mod bbox;
pub mod contours;
pub use self::bbox::{
    render_crs_bbox, render_crs_bbox_with_ortho, render_exact_f64_array,
    render_exact_f64_array_with_ortho, render_mercator_bbox, render_mercator_bbox_with_ortho,
    render_native_preview, render_native_preview_stats, render_wgs84_bbox,
    render_wgs84_bbox_stats, render_wgs84_bbox_stats_with_ortho, render_wgs84_bbox_with_ortho,
};
pub(crate) use self::bbox::{render_bbox_impl_with_ortho, resolve_cog_grid_for_bbox};
mod compute;
mod metadata;
pub mod point_batch;
pub mod profile;
mod polygon;

pub(crate) use self::band_stats::{compute_f64_band_stats, gpu_band_stats_to_json};
pub use self::band_stats::{
    BandHistogram, BandStats, StatCount, StatScalar, StatsOptions, compute_f32_band_stats,
    compute_f32_band_stats_with_engine,
};
pub use self::compute::{
    compute_statistics, compute_statistics_with_options,
    compute_statistics_with_options_and_ortho,
};
pub use self::metadata::{
    build_cog_info, build_cog_info_geojson, build_cog_info_geojson_with_ortho,
    build_cog_info_with_ortho, build_cog_validate, build_map_html, build_tilejson,
    build_tilejson_with_ortho, build_wmts_capabilities, build_wmts_capabilities_multi,
};
pub(crate) use self::metadata::xml_escape;
pub use self::polygon::{
    PolygonMask, extract_geojson_crs, zone_geometry_to_geojson, zone_value_to_json,
};
pub use crate::algorithms::{
    SUPPORTED_ALGORITHMS, get_algorithm_json, is_supported_algorithm, list_algorithms_json,
};

/// TiTiler-compatible `/cog/point/{lon},{lat}` exact point query (delegates to shared Morton-ordered [`point_batch`]).
pub async fn query_point(
    engine: &TileEngine,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<serde_json::Value, EngineError> {
    query_point_with_ortho(
        engine,
        cog,
        lon,
        lat,
        unscale,
        nodata_override,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

/// [`query_point`] with explicit RPC00B height / DEM orthorectification options.
pub async fn query_point_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(EngineError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    };
    let sampled = point_batch::sample_cog_points_at_ifd_with_ortho(
        engine,
        cog,
        0,
        &[(norm_lon, lat)],
        None,
        ResampleMode::Nearest,
        unscale,
        nodata_override,
        0,
        ortho,
    )
    .await?;
    if sampled.blocks_fetched == 0 {
        return Err(EngineError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    }
    let values = sampled
        .values_as_json_rows()
        .into_iter()
        .next()
        .unwrap_or_default();
    Ok(serde_json::json!({
        "coordinates": [lon, lat],
        "values": values,
        "band_names": sampled.band_names,
        "band_descriptions": sampled.band_descriptions,
    }))
}
