//! Server stats entrypoints & re-exports delegating to [`cogzilla_tiler`].

pub use crate::api::list_algorithms_json;
pub use crate::api::metadata::{WmtsParams, build_wmts_capabilities, build_wmts_capabilities_multi};
pub use cogzilla_tiler::algorithms::get_algorithm_json;
pub use cogzilla_tiler::band_stats::{StatsOptions, compute_f32_band_stats};
pub use cogzilla_tiler::encode::{encode_auto_image, encode_rgba_output, encode_rgba_output_colour};
pub use cogzilla_tiler::metadata::build_map_html;
pub use cogzilla_tiler::deps::zonal::polygon::{PolygonMask, extract_geojson_crs};

pub mod auto_rescale;
pub use self::auto_rescale::AutoRescaleCache;
