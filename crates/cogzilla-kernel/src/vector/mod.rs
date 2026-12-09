//! Raster-to-vector extraction (marching-squares contours, isobands, polygonization)
//! and Mapbox Vector Tile 2.1 (MVT) encoding.
//!
//! The algorithms live in the external [`isoline`] crate and are re-exported here
//! under their historical module paths; only the cogzilla-specific
//! [`quantized_mesh`] encoder is implemented in this crate.

pub use isoline::{contours, isobands, mvt, polygonize};

pub use isoline::{
    ContourGrid, ContourLevel, DEFAULT_MAX_CONTOUR_VERTICES, DEFAULT_MVT_BUFFER,
    DEFAULT_MVT_EXTENT, GeomType, IsobandLevel, MvtFeature, MvtLayer, MvtValue,
    PolygonizedClass, encode_lines_mvt, encode_mvt_tile, encode_polygons_mvt, march_contours,
    march_isobands, orient_ring_y_up, polygonize_grid, shoelace_2x_f64, shoelace_2x_i64,
};

pub mod quantized_mesh;
