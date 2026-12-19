//! Raster-to-vector extraction (marching-squares contours, isobands, polygonization)
//! and Mapbox Vector Tile 2.1 (MVT) encoding.
//!
//! The algorithms live in the external [`isoline`] crate: build a [`NodeGrid`] (contours and
//! isobands over grid nodes) or a [`CellGrid`] (polygonize classes per cell) and encode with
//! [`mvt::Layer`] / [`mvt::encode_tile`]. The cogzilla-specific pieces implemented here are
//! the [`quantized_mesh`] encoder and the ring helpers in [`ring`].

pub use isoline::{
    CellGrid, ClassPolygons, Contour, Error, GridError, Isoband, Limits, NodeGrid, Polygon,
    Resource, Scalar, mvt,
};

pub mod quantized_mesh;
pub mod ring;

pub use ring::{orient_ring_y_up, shoelace_2x_f64, shoelace_2x_i64, sutherland_hodgman_clip_ring};
