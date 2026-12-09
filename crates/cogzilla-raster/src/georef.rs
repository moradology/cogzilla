//! Georeferencing vocabulary (GeoTIFF geokeys, GCP fits, RPC00B coefficients) re-exported from
//! the external `pure-proj` crate so all workspace crates share one nominal type.

pub use pure_proj::{
    GcpFit, GcpPoly, GeoKeys, RpcCoeffs, SHIFTED_GCS, WGS84_LIKE_GCS, fit_gcps, is_geographic_epsg,
};
