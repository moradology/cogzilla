//! Web Mercator (EPSG:3857) tile and coordinate math.
//!
//! Coordinate math is re-exported from the external `pure-proj-core` crate. [`TileCoord`] is
//! cogzilla's own tile address: it names a tile in *any* OGC TileMatrixSet (for example
//! `WGS1984Quad` is `2^(z+1)` tiles wide), so unlike [`XyzTile`] it is not validated against the
//! square `2^z x 2^z` Web Mercator grid. Convert with [`TileCoord::to_xyz`] where the
//! Web Mercator grid applies.

use pure_proj_core::Bounds;

pub use pure_proj_core::tiles::TileCoord as XyzTile;
pub use pure_proj_core::tiles::{
    MAX_TILE_ZOOM, ORIGIN_SHIFT, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R, lonlat_deg_to_mercator,
    lonlat_deg_to_mercator_checked, mercator_cos_lat, mercator_to_lonlat_deg,
    mercator_to_lonlat_rad,
};

/// A `(z, x, y)` tile address in some TileMatrixSet, not validated against any grid.
///
/// Callers validate it against their TileMatrixSet's matrix dimensions; Web Mercator math
/// goes through [`TileCoord::to_xyz`] or the helpers in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileCoord {
    /// Zoom level (tile matrix identifier).
    pub z: u8,
    /// Tile column.
    pub x: u32,
    /// Tile row.
    pub y: u32,
}

impl TileCoord {
    /// Tile address `(z, x, y)`.
    #[inline]
    pub const fn new(z: u8, x: u32, y: u32) -> Self {
        Self { z, x, y }
    }

    /// Zoom level.
    #[inline]
    pub const fn z(self) -> u8 {
        self.z
    }

    /// Tile column.
    #[inline]
    pub const fn x(self) -> u32 {
        self.x
    }

    /// Tile row.
    #[inline]
    pub const fn y(self) -> u32 {
        self.y
    }

    /// This address as a validated Web Mercator XYZ tile, or `None` when it lies outside the
    /// `2^z x 2^z` grid (or `z > MAX_TILE_ZOOM`).
    #[inline]
    pub const fn to_xyz(self) -> Option<XyzTile> {
        XyzTile::new(self.z, self.x, self.y)
    }

    /// The nearest valid Web Mercator XYZ tile (zoom and indices clamped into range).
    #[inline]
    pub fn clamped_xyz(self) -> XyzTile {
        let z = self.z.min(MAX_TILE_ZOOM);
        // `z <= 32`, so the last index `2^z - 1` fits in `u32`.
        let last = ((1u64 << z) - 1) as u32;
        XyzTile::new(z, self.x.min(last), self.y.min(last))
            .unwrap_or_else(|| unreachable!("a clamped tile address is inside the grid"))
    }
}

impl From<XyzTile> for TileCoord {
    #[inline]
    fn from(t: XyzTile) -> Self {
        Self::new(t.z(), t.x(), t.y())
    }
}

/// Web Mercator (`EPSG:3857`) bounding box of an XYZ tile, in metres.
///
/// Addresses outside the `2^z x 2^z` grid are extrapolated along the same lattice (so they
/// never intersect the world), which lets generic TileMatrixSet routes reject them by
/// intersection instead of special-casing them.
#[inline(always)]
pub fn tile_bounds_3857(tile: TileCoord) -> Bounds {
    if let Some(xyz) = tile.to_xyz() {
        return pure_proj_core::tiles::tile_bounds_3857(xyz);
    }
    let n = f64::from(2u8).powi(i32::from(tile.z));
    let span = (2.0 * ORIGIN_SHIFT) / n;
    let min_x = -ORIGIN_SHIFT + f64::from(tile.x) * span;
    let max_y = ORIGIN_SHIFT - f64::from(tile.y) * span;
    Bounds::new(min_x, max_y - span, min_x + span, max_y)
}

/// Physical ground pixel spacing `(dx_m, dy_m)` in metres for an `n x n` `EPSG:3857` tile
/// (see [`pure_proj_core::tiles::tile_ground_dxy_3857`]); out-of-grid addresses use the nearest
/// valid tile.
#[inline]
pub fn tile_ground_dxy_3857(tile: TileCoord, n: u32) -> (f64, f64) {
    pure_proj_core::tiles::tile_ground_dxy_3857(tile.clamped_xyz(), n)
}
