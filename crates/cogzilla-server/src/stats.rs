//! Server stats entrypoints & re-exports delegating to [`cogzilla_tiler`] and [`cogzilla_zonal`].

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;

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

/// TiTiler-compatible `/cog/point/{lon},{lat}` exact point query (delegates to shared Morton-ordered `cogzilla_tiler::point_batch`).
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
        &cogzilla_tiler::ortho::OrthoOptions::default(),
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
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(EngineError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    };
    let sampled = cogzilla_tiler::point_batch::sample_cog_points_at_ifd_with_ortho(
        &engine.tiler,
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
