//! Mosaic compositing ([`MosaicReader`]), 2..=4-window temporal change algebra
//! ([`MosaicDiffReader`]), `MOSAIC_SCENES_AHEAD` short-circuiting, and GPU mosaic compositing
//! ([`FoldGpuExt`]).

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod bitemporal;

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod bitemporal_points;

#[cfg(all(
    test,
    feature = "native-io",
    feature = "zonal",
    not(target_arch = "wasm32")
))]
mod temporal_test_support;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod catalog_ops;

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod composite_ops;

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod count;

pub mod engine;
pub(crate) mod fold;
pub mod gpu;
pub(crate) mod loader;
pub mod reader;

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod render_ops;

#[cfg(all(
    feature = "parquet",
    feature = "native-io",
    not(target_arch = "wasm32")
))]
pub use catalog_ops::{BoundedGeoparquetCache, MAX_GEOPARQUET_CACHE_ENTRIES};
pub use engine::{
    MAX_PLANES_PER_RASTER, MOSAIC_SCENES_AHEAD, on_one_grid, value_bands, wanted_bands,
};
pub use gpu::FoldGpuExt;
pub use reader::{
    MosaicAssetPoint, MosaicDiffReader, MosaicQuery, MosaicReader, MosaicRenderReport,
    MosaicWindowSpec,
};

/// Keep one ordered result and one scan limit across the antimeridian.
async fn lookup_wgs84<T: PartialEq, F>(
    [w, s, e, n]: [f64; 4],
    supports_wrapped_bbox: bool,
    scan_limit: Option<usize>,
    lookup: impl Fn([f64; 4]) -> F,
) -> Result<Vec<T>, crate::error::TilerError>
where
    F: Future<Output = Result<Vec<T>, cogzilla_catalog::CatalogError>>,
{
    // Inverse Mercator can overshoot the world edge by one ULP.
    let world_edge = |lon: f64| {
        if lon.abs() == 180.0_f64.next_up() {
            180.0_f64.copysign(lon)
        } else {
            lon
        }
    };
    let invalid_extent = || crate::error::TilerError::invalid_bbox("invalid WGS84 extent");
    if !s.is_finite() || !n.is_finite() {
        return Err(invalid_extent());
    }
    let s = s.clamp(-90.0, 90.0);
    let n = n.clamp(-90.0, 90.0);
    let [west, south, east, north] = cogzilla_raster::Wgs84Extent::from_bounds([
        world_edge(w),
        s.min(n),
        world_edge(e),
        s.max(n),
    ])
    .ok_or_else(invalid_extent)?
    .to_array();

    // Wrap-aware catalogs can order by priority or datetime across both halves.
    let split = west > east && !supports_wrapped_bbox;
    let first_east = if split { 180.0 } else { east };
    let mut scenes = lookup([west, south, first_east, north]).await?;
    if !split {
        // Coverage pruning can retain redundant scenes beyond the catalog's scan limit.
        return Ok(scenes);
    }
    let limit = scan_limit.unwrap_or(usize::MAX);
    scenes.truncate(limit);
    if scenes.len() < limit {
        // Keep the full limit on the second lookup. Its prefix may consist
        // entirely of scenes already returned by the first half.
        for scene in lookup([-180.0, south, east, north]).await? {
            if !scenes.contains(&scene) {
                scenes.push(scene);
                if scenes.len() == limit {
                    break;
                }
            }
        }
    }
    Ok(scenes)
}

#[cfg(test)]
mod tests;
