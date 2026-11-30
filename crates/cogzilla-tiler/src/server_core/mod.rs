//! Pure server-core domain, rendering, formatting, OGC, HTML, and parsing logic
//! extracted from `cogzilla-server` so the HTTP server remains a thin shell and
//! all non-HTTP logic is reusable across native, Lambda, Python, and `wasm32` targets.

#[cfg(feature = "server-compat")]
pub use crate::algorithm_math;
#[cfg(not(feature = "server-compat"))]
pub(crate) use crate::algorithm_math;
pub mod algorithm_params;
pub mod band_request;
pub mod dataset;
pub mod dims;
pub mod format;
pub mod html;
pub mod ogc;
pub mod paint;
pub mod parsing;
pub mod point;
pub mod statistics;
pub mod wms;
pub mod array_resolve;
