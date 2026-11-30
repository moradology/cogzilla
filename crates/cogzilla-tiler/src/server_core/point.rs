//! TiTiler-compatible `/cog/point/{lon},{lat}` exact point query helper over [`TilerContext`].

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;

/// Exact point query at `(lon, lat)` with default orthorectification options.
pub async fn query_point<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<serde_json::Value, TilerError> {
    query_point_with_ortho(
        tiler,
        cog,
        lon,
        lat,
        unscale,
        nodata_override,
        &OrthoOptions::default(),
    )
    .await
}

/// [`query_point`] with explicit RPC00B height / DEM orthorectification options.
pub async fn query_point_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &OpenedCog,
    lon: f64,
    lat: f64,
    unscale: bool,
    nodata_override: Option<f32>,
    ortho: &OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::NotFound(format!(
            "point ({lon}, {lat}) is outside dataset bounds"
        )));
    };
    let sampled = crate::point_batch::sample_cog_points_at_ifd_with_ortho(
        tiler,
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
        return Err(TilerError::NotFound(format!(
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
