//! Pure Web Mercator (`EPSG:3857`) tile coordinate and projection helpers.
//!
//! Zero external dependencies so format crates (like `cogzilla-pmtiles`), `cogzilla-proj`,
//! `cogzilla-tms`, and higher layers share one canonical [`TileCoord`] and Web Mercator
//! math definition.

use std::f64::consts::FRAC_PI_2;

/// Spherical Web Mercator (EPSG:3857) semi-major radius in meters.
pub const WEB_MERCATOR_R: f64 = 6_378_137.0;
/// Half world circumference in Web Mercator meters (`pi * R`).
pub const ORIGIN_SHIFT: f64 = std::f64::consts::PI * WEB_MERCATOR_R;
/// Maximum Web Mercator latitude in degrees (`atan(sinh(pi)) * 180 / pi`).
pub const WEB_MERCATOR_MAX_LAT: f64 = 85.051_128_779_806_59;

/// XYZ slippy-map tile address `(z, x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileCoord {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// Web Mercator (`EPSG:3857`) bounding box of an XYZ tile: `(min_x, min_y, max_x, max_y)`.
#[inline(always)]
pub fn tile_bounds_3857(tile: TileCoord) -> (f64, f64, f64, f64) {
    let n = (1u64 << tile.z) as f64;
    let span = (2.0 * ORIGIN_SHIFT) / n;
    let min_x = -ORIGIN_SHIFT + (tile.x as f64) * span;
    let max_x = min_x + span;
    let max_y = ORIGIN_SHIFT - (tile.y as f64) * span;
    let min_y = max_y - span;
    (min_x, min_y, max_x, max_y)
}

/// Inverse Web Mercator: `(mx, my)` in meters -> `(lon_rad, lat_rad)`.
#[inline(always)]
pub fn mercator_to_lonlat_rad(mx: f64, my: f64) -> (f64, f64) {
    let lon = mx / WEB_MERCATOR_R;
    let lat = 2.0 * (my / WEB_MERCATOR_R).exp().atan() - FRAC_PI_2;
    (lon, lat)
}

/// Inverse Web Mercator: `(mx, my)` in meters -> `(lon_deg, lat_deg)`.
#[inline(always)]
pub fn mercator_to_lonlat_deg(mx: f64, my: f64) -> (f64, f64) {
    let (lon, lat) = mercator_to_lonlat_rad(mx, my);
    (lon.to_degrees(), lat.to_degrees())
}

/// Forward Web Mercator (`EPSG:3857`) for tile-matrix (`WebMercatorQuad`) operations:
/// `(lon_deg, lat_deg)` -> `(mx, my)` in metres.
///
/// Explicitly clamps `lat_deg` to `[-WEB_MERCATOR_MAX_LAT, +WEB_MERCATOR_MAX_LAT]`
/// (~`±85.051129°`) so the resulting northing stays within `[-ORIGIN_SHIFT, +ORIGIN_SHIFT]`
/// (the square `WebMercatorQuad` world extent). Use [`lonlat_deg_to_mercator_checked`] for
/// an unclamped, domain-checked point projection over `(-90°, +90°)`.
#[inline(always)]
pub fn lonlat_deg_to_mercator(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    forward_mercator(lon_deg, lat_deg.clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT))
}

#[inline]
fn forward_mercator(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    (lon_deg.to_radians() * WEB_MERCATOR_R, lat_deg.to_radians().tan().asinh() * WEB_MERCATOR_R)
}

/// Checked forward Web Mercator (`EPSG:3857`) projection without tile-matrix latitude clamping:
/// `(lon_deg, lat_deg)` -> `Option<(mx, my)>` in metres.
///
/// Evaluates the spherical Web Mercator formula `x = R * lon_rad`,
/// `y = R * asinh(tan(lat_rad))` on the open latitude domain `(-90°, +90°)` with finite
/// longitudes. Unlike [`lonlat_deg_to_mercator`], latitudes above `±WEB_MERCATOR_MAX_LAT`
/// (~`±85.051129°`) are projected directly rather than clamped to the `WebMercatorQuad` tile
/// edge; non-finite inputs, latitudes outside `(-90°, +90°)` (including the `±90°` pole
/// singularities), and non-finite outputs return `None`.
#[inline]
pub fn lonlat_deg_to_mercator_checked(lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg.abs() >= 90.0 {
        return None;
    }
    let (mx, my) = forward_mercator(lon_deg, lat_deg);
    (mx.is_finite() && my.is_finite()).then_some((mx, my))
}

/// Web Mercator conformal scale inverse `cos(lat)` at northing `my` (metres), clamped away
/// from the poles so physical ground distances stay strictly positive.
#[inline(always)]
pub fn mercator_cos_lat(my: f64) -> f64 {
    let (_, lat_rad) = mercator_to_lonlat_rad(0.0, my);
    lat_rad.cos().max(1e-6)
}

/// Physical ground pixel spacing `(dx_m, dy_m)` in metres for an `n x n` `EPSG:3857` tile,
/// scaling Web Mercator metres by `cos(lat)` at the tile centre latitude.
#[inline]
pub fn tile_ground_dxy_3857(tile: TileCoord, n: u32) -> (f64, f64) {
    let (bx0, by0, bx1, by1) = tile_bounds_3857(tile);
    let d_3857 = (bx1 - bx0) / (n.max(1) as f64);
    let gm = d_3857 * mercator_cos_lat(0.5 * (by0 + by1));
    (gm, gm)
}

#[cfg(test)]
mod tests;
