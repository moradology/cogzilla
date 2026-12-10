//! Raster-to-vector extraction (marching-squares contours, isobands, polygonization)
//! and Mapbox Vector Tile 2.1 (MVT) encoding.
//!
//! The algorithms live in the external [`isoline`] crate: build a [`NodeGrid`] (contours and
//! isobands over grid nodes) or a [`CellGrid`] (polygonize classes per cell) and encode with
//! [`mvt::Layer`] / [`mvt::encode_tile`]. The cogzilla-specific pieces implemented here are
//! the [`quantized_mesh`] encoder, the ring helpers in [`ring`], and the raw MVT command
//! encoders in [`mvt_raw`].

pub use isoline::{
    CellGrid, ClassPolygons, Contour, Error, GridError, Isoband, Limits, NodeGrid, Polygon,
    Resource, mvt,
};

pub mod mvt_raw;
pub mod quantized_mesh;
pub mod ring;

pub use mvt_raw::{GeomType, MvtFeature, encode_lines_mvt, encode_polygons_mvt};
pub use ring::{orient_ring_y_up, shoelace_2x_f64, shoelace_2x_i64, sutherland_hodgman_clip_ring};
