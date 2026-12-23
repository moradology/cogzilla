//! RPC00B / RPC00A metadata parsers (GeoTIFF Tag 50844 and `.RPB` sidecar text files),
//! delegated to `cog-header` and returning `cogzilla-raster`'s [`RpcCoeffs`].
//!
//! Plain data [`RpcCoeffs`] lives in `cogzilla-raster`; validation and tangent-affine math live
//! on that type.

pub use cogzilla_raster::RpcCoeffs;

/// Parse a GDAL-style boolean flag (`YES` / `TRUE` / `1`, case-insensitive, trimmed).
pub fn parse_bool_flag(s: &str) -> bool {
    let t = s.trim();
    t.eq_ignore_ascii_case("yes") || t.eq_ignore_ascii_case("true") || t == "1"
}

/// Parse the 92-double `RPCCoefficientTag` (TIFF Tag 50844) layout.
pub fn parse_rpc_tag_50844(vals: &[f64], pixel_is_area: bool) -> Option<RpcCoeffs> {
    cog_header::Rpc::from_tag_50844(vals, pixel_is_area)
        .ok()
        .map(|r| r.into_coeffs())
}

/// Parse an `.RPB` sidecar (RPC00B or RPC00A) into [`RpcCoeffs`].
pub fn parse_rpc_rpb(text: &str) -> Option<RpcCoeffs> {
    cog_header::Rpc::from_rpb(text)
        .ok()
        .map(|r| r.into_coeffs())
}
