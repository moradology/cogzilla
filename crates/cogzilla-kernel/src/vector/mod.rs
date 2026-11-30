//! Raster-to-vector extraction (marching-squares contours, isobands, polygonization)
//! and Mapbox Vector Tile 2.1 (MVT) encoding.

pub mod contours;
pub mod isobands;
pub mod mvt;
pub mod polygonize;

pub use contours::{
    ContourGrid, ContourLevel, DEFAULT_MAX_CONTOUR_VERTICES, march_contours,
};
pub use isobands::{IsobandLevel, march_isobands};
pub use mvt::{
    DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT, GeomType, MvtFeature, MvtLayer, MvtValue,
    encode_lines_mvt, encode_mvt_tile, encode_polygons_mvt, orient_ring_y_up,
    shoelace_2x_f64, shoelace_2x_i64,
};
pub use polygonize::{PolygonizedClass, polygonize_grid};
