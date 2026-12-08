//! Raster-to-vector extraction (marching-squares contours, isobands, polygonization)
//! and Mapbox Vector Tile 2.1 (MVT) encoding.

pub mod contours;
pub mod isobands;
pub mod mvt;
pub mod polygonize;
pub mod quantized_mesh;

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

/// Choose the smallest positive turn from the backward edge in Y-down grid coordinates.
fn take_rightmost_unvisited(
    prev: [f64; 2],
    cur: [f64; 2],
    candidates: &[usize],
    visited: &mut [bool],
    endpoint: impl Fn(usize) -> [f64; 2],
) -> Option<usize> {
    let angle = |p: [f64; 2]| (p[1] - cur[1]).atan2(p[0] - cur[0]);
    let base = angle(prev);
    let mut best = None;
    let mut best_turn = f64::INFINITY;
    for &idx in candidates {
        if visited[idx] {
            continue;
        }
        let mut turn = base - angle(endpoint(idx));
        if turn <= 0.0 {
            turn += std::f64::consts::TAU;
        }
        if turn < best_turn {
            best = Some(idx);
            best_turn = turn;
        }
    }
    let idx = best?;
    visited[idx] = true;
    Some(idx)
}
