//! Mosaic compositing ([`MosaicReader`]), 2..=4-window temporal change algebra
//! ([`MosaicDiffReader`]), `MOSAIC_SCENES_AHEAD` short-circuiting, and GPU mosaic compositing
//! ([`FoldGpuExt`]).

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "server-compat"))]
#[doc(hidden)]
pub mod bitemporal;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(feature = "server-compat")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod bitemporal;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "server-compat"))]
#[doc(hidden)]
pub mod bitemporal_points;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(feature = "server-compat")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod bitemporal_points;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "server-compat"))]
#[doc(hidden)]
pub mod catalog_ops;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(feature = "server-compat")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod catalog_ops;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "server-compat"))]
#[doc(hidden)]
pub mod composite_ops;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(feature = "server-compat")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod composite_ops;

pub mod engine;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) mod fold;
pub mod gpu;
pub mod reader;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "server-compat"))]
#[doc(hidden)]
pub mod render_ops;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(feature = "server-compat")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod render_ops;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use catalog_ops::{BoundedGeoparquetCache, MAX_GEOPARQUET_CACHE_ENTRIES};
pub use engine::{
    MAX_PLANES_PER_RASTER, MOSAIC_SCENES_AHEAD, on_one_grid, value_bands, wanted_bands,
};
pub use gpu::FoldGpuExt;
pub use reader::{
    MosaicAssetPoint, MosaicDiffReader, MosaicQuery, MosaicReader, MosaicRenderReport,
    MosaicWindowSpec,
};
