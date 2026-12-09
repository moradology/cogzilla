//! Web Mercator (EPSG:3857) tile and coordinate math re-exported from the external `pure-proj`
//! crate so all workspace crates share one canonical [`TileCoord`].

pub use pure_proj::mercator::{
    ORIGIN_SHIFT, TileCoord, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R, lonlat_deg_to_mercator,
    lonlat_deg_to_mercator_checked, mercator_cos_lat, mercator_to_lonlat_deg,
    mercator_to_lonlat_rad, tile_bounds_3857, tile_ground_dxy_3857,
};
