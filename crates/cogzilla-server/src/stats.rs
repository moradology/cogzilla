//! Server stats entrypoints & re-exports delegating to [`cogzilla_tiler`] and [`cogzilla_zonal`].

use cogzilla_io::OpenedCog;

pub use cogzilla_tiler::algorithms::{
    SUPPORTED_ALGORITHMS, get_algorithm_json, is_supported_algorithm, list_algorithms_json,
};
pub use cogzilla_tiler::band_stats::{
    BandHistogram, BandStats, StatCount, StatScalar, StatsOptions, compute_f32_band_stats,
    compute_f64_band_stats, gpu_band_stats_to_json,
};
pub use cogzilla_tiler::encode::{encode_auto_image, encode_rgba_output, encode_rgba_output_colour};
pub use cogzilla_tiler::metadata::{
    build_map_html, build_wmts_capabilities, build_wmts_capabilities_multi, xml_escape,
};
pub use cogzilla_zonal::histogram::HistDtype;
pub use cogzilla_zonal::polygon::{
    PolygonMask, extract_geojson_crs, zone_geometry_to_geojson, zone_value_to_json,
};

use crate::engine::{EngineError, TileEngine};
pub mod auto_rescale;
pub use self::auto_rescale::AutoRescaleCache;

/// TiTiler-compatible `/cog/point/{lon},{lat}` exact point query.
pub async fn query_point(
    engine: &TileEngine,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::server_core::point::query_point(
        &engine.tiler,
        cog,
        lon,
        lat,
        unscale,
        nodata_override,
    )
    .await
    .map_err(Into::into)
}

/// [`query_point`] with explicit RPC00B height / DEM orthorectification options.
pub async fn query_point_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::server_core::point::query_point_with_ortho(
        &engine.tiler,
        cog,
        lon,
        lat,
        unscale,
        nodata_override,
        ortho,
    )
    .await
    .map_err(Into::into)
}
