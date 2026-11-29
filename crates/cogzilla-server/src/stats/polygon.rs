//! Re-export shim for polygon mask & GeoJSON CRS utilities extracted to [`cogzilla_zonal::polygon`].

pub use cogzilla_zonal::polygon::{
    PolygonMask, extract_geojson_crs, zone_geometry_to_geojson, zone_value_to_json,
};
