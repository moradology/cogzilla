//! Georeferencing vocabulary (GeoTIFF geokeys, GCP fits, RPC00B coefficients) re-exported from
//! the external `pure-proj` crate so all workspace crates share one nominal type.

pub use pure_proj::geotiff::{GeoKeyError, GeoKeys, is_geographic_epsg};
pub use pure_proj::sensor::{GcpFit, GcpPoly, RpcCoeffs, fit_gcps};
