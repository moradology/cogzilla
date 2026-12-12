//! RPC00B / RPC00A metadata parsers (GeoTIFF Tag 50844, GDAL `RPC` domain XML items, and `.RPB`
//! sidecar text files), delegated to `cog-header` and returning `cogzilla-raster`'s
//! [`RpcCoeffs`].
//!
//! Plain data [`RpcCoeffs`] lives in `cogzilla-raster`; validation and tangent-affine math live
//! on that type.

use crate::convert::rpc_coeffs;

pub use cogzilla_raster::RpcCoeffs;

/// Parse a GDAL-style boolean flag (`YES` / `TRUE` / `1`, case-insensitive, trimmed).
pub fn parse_bool_flag(s: &str) -> bool {
    let t = s.trim();
    t.eq_ignore_ascii_case("yes") || t.eq_ignore_ascii_case("true") || t == "1"
}

/// Validate an [`RpcCoeffs`] struct (delegates to [`RpcCoeffs::is_valid`]).
#[inline]
pub fn rpc_is_valid(rpc: &RpcCoeffs) -> bool {
    rpc.is_valid()
}

/// Compute a 1st-order tangent [`cogzilla_raster::Affine2D`] (delegates to [`RpcCoeffs::nominal_tangent_affine`]).
#[inline]
pub fn rpc_nominal_tangent_affine(rpc: &RpcCoeffs) -> Option<cogzilla_raster::Affine2D> {
    rpc.nominal_tangent_affine()
}

/// Nominal full-resolution GSD in degrees/pixel (delegates to [`RpcCoeffs::nominal_deg_per_px`]).
#[inline]
pub fn rpc_nominal_deg_per_px(rpc: &RpcCoeffs) -> Option<(f64, f64)> {
    rpc.nominal_deg_per_px()
}

/// Parse the 92-double `RPCCoefficientTag` (TIFF Tag 50844) layout.
pub fn parse_rpc_tag_50844(vals: &[f64], pixel_is_area: bool) -> Option<RpcCoeffs> {
    cog_header::rpc::parse_rpc_tag_50844(vals, pixel_is_area)
        .ok()
        .map(|r| rpc_coeffs(r.into_coeffs()))
}

/// Parse GDAL `RPC`-domain `GDAL_METADATA` items (`LINE_OFF`, `SAMP_NUM_COEFF`, ...).
pub fn parse_rpc_gdal_metadata_items(
    items: &[(&str, &str)],
    pixel_is_area: bool,
) -> Option<RpcCoeffs> {
    cog_header::rpc::parse_rpc_gdal_metadata_items(items.iter().copied(), pixel_is_area)
        .ok()
        .map(|r| rpc_coeffs(r.into_coeffs()))
}

/// Parse an `.RPB` sidecar (RPC00B or RPC00A) into [`RpcCoeffs`].
pub fn parse_rpc_rpb(text: &str) -> Option<RpcCoeffs> {
    cog_header::rpc::parse_rpc_rpb(text)
        .ok()
        .map(|r| rpc_coeffs(r.into_coeffs()))
}
