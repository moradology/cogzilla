use super::ShiftGrid;
use crate::CrsModel;
use std::sync::Arc;

/// 4×4 grid whose offsets are linear in (col, row), so bilinear sampling is exact.
fn grid(west: f64, north: f64, step: f64, pixel_is_point: bool) -> ShiftGrid {
    let (mut dlon, mut dlat) = (Vec::new(), Vec::new());
    for r in 0..4 {
        for c in 0..4 {
            dlon.push(1e-4 * (c as f64 + 2.0 * r as f64));
            dlat.push(3e-5 * c as f64 - 2e-5 * r as f64);
        }
    }
    ShiftGrid::new(west, north, step, step, 4, 4, pixel_is_point, dlon, dlat).unwrap()
}

fn close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-15 && (a.1 - b.1).abs() < 1e-15
}

#[test]
fn bilinear_interior_edges_and_nan() {
    let g = grid(140.0, -30.0, 1.0, true);
    // col 1.5, row 1.25
    assert!(close(g.sample(141.5, -31.25).unwrap(), (1e-4 * 4.0, 3e-5 * 1.5 - 2e-5 * 1.25)));
    // Exact far corner is inside; a hair beyond is not.
    assert!(close(g.sample(143.0, -33.0).unwrap(), (1e-4 * 9.0, 3e-5 * 3.0 - 2e-5 * 3.0)));
    assert!(g.sample(143.01, -32.0).is_none());
    assert!(g.sample(141.0, -29.99).is_none());

    let mut dlon = vec![0.0; 16];
    dlon[5] = f64::NAN; // (col 1, row 1)
    let holed = ShiftGrid::new(140.0, -30.0, 1.0, 1.0, 4, 4, true, dlon, vec![0.0; 16]).unwrap();
    assert!(holed.sample(141.5, -31.5).is_none());
    assert_eq!(holed.sample(142.5, -32.5), Some((0.0, 0.0)));
    assert!(ShiftGrid::new(0.0, 0.0, 1.0, 1.0, 4, 4, true, vec![0.0; 15], vec![0.0; 16]).is_none());
}

#[test]
fn pixel_is_area_offsets_half_cell() {
    let point = grid(140.0, -30.0, 1.0, true);
    let area = grid(140.0, -30.0, 1.0, false);
    // The area grid's pixel (1, 2) centre sits half a cell inside the tiepoint corner.
    assert_eq!(area.sample(141.5, -32.5), point.sample(141.0, -32.0));
    assert!(area.sample(140.25, -31.0).is_none());
    assert!(point.sample(140.25, -31.0).is_some());
    assert_ne!(point, area);
}

#[test]
fn wraps_longitude_into_grid_domain() {
    let global = grid(0.0, 60.0, 120.0, true); // centres at 0, 120, 240, 360
    assert_eq!(global.sample(-60.0, 0.0), global.sample(300.0, 0.0));
    assert!(global.sample(-60.0, 0.0).is_some());
    let west = grid(-10.0, 50.0, 1.0, true); // centres at -10..-7
    assert_eq!(west.sample(352.0, 48.0), west.sample(-8.0, 48.0));
    assert!(west.sample(352.0, 48.0).is_some());
}

#[test]
fn forward_inverse_round_trip() {
    let g = grid(140.0, -30.0, 1.0, true);
    for (lon, lat) in [(140.3, -30.2), (141.7, -32.9), (142.95, -31.1)] {
        let (x, y) = g.forward(lon, lat).unwrap();
        assert!((x - lon).abs() > 1e-5);
        let (bl, bt) = g.inverse(x, y).unwrap();
        assert!((bl - lon).abs() < 1e-12 && (bt - lat).abs() < 1e-12, "{lon},{lat}");
    }
}

#[test]
fn inverse_rejects_non_convergence() {
    // dlon = col (1°/°): the fixed-point map flips 2 → 0 → 2 forever around the root at 1.
    let dlon: Vec<f64> = (0..16).map(|i| f64::from(i % 4)).collect();
    let g = ShiftGrid::new(0.0, 3.0, 1.0, 1.0, 4, 4, true, dlon, vec![0.0; 16]).unwrap();
    assert_eq!(g.forward(1.0, 1.0), Some((2.0, 1.0)));
    assert!(g.inverse(2.0, 1.0).is_none());
}

#[test]
fn inverse_seeds_edge_targets_inside_grid() {
    let g = grid(0.0, 3.0, 1.0, true); // centres 0..=3 in both axes
    for (lon, lat) in [(3.0, 1.0), (3.0, 0.0), (0.0, 0.0)] {
        let (x, y) = g.forward(lon, lat).unwrap();
        assert!(g.sample(x, y).is_none(), "target {x},{y} should fall outside the grid");
        let (bl, bt) = g.inverse(x, y).unwrap();
        assert!((bl - lon).abs() < 1e-10 && (bt - lat).abs() < 1e-10, "{lon},{lat} -> {bl},{bt}");
        let (fx, fy) = g.forward(bl, bt).unwrap();
        assert!((fx - x).abs() < 1e-10 && (fy - y).abs() < 1e-10);
    }
}

#[test]
fn periodic_grid_interpolates_across_seam() {
    // Centres at 0, 90, 180, 270 with no duplicated 360° column.
    let dlon: Vec<f64> = (0..8).map(|i| [1.0, 2.0, 3.0, 4.0][i % 4]).collect();
    let g = ShiftGrid::new(0.0, 10.0, 90.0, 10.0, 4, 2, true, dlon, vec![0.0; 8]).unwrap();
    assert_eq!(g.sample(315.0, 5.0), Some((2.5, 0.0)));
    assert_eq!(g.sample(-45.0, 5.0), Some((2.5, 0.0)));
    assert_eq!(g.sample(-0.0, 5.0), Some((1.0, 0.0)));
    assert_eq!(g.sample(45.0, 5.0), Some((1.5, 0.0)));
}

#[test]
fn crs_model_with_grid() {
    let g = Arc::new(grid(140.0, -30.0, 1.0, true));
    for code in [4283, 7844, 4267] {
        let base = CrsModel::from_epsg(code).unwrap();
        assert!(base.shift_grid().is_none(), "{code}: no grid unless attached");
        let shifted = base.clone().with_shift_grid(Arc::clone(&g));
        assert_eq!(shifted.without_shift_grid(), base);
        assert_eq!(shifted.epsg(), base.epsg());
        assert!(shifted.is_geographic());
    }

    let gda94 = CrsModel::from_epsg(4283).unwrap();
    let shifted = gda94.clone().with_shift_grid(Arc::clone(&g));
    let (lon, lat) = shifted.to_lonlat_deg(141.5, -31.25);
    assert!(close((lon, lat), g.forward(141.5, -31.25).unwrap()));
    let (x, y) = shifted.from_lonlat_deg(lon, lat);
    assert!((x - 141.5).abs() < 1e-12 && (y + 31.25).abs() < 1e-12);
    // Outside the grid: no shift (Helmert-free base) instead of failing.
    assert_eq!(shifted.to_lonlat_deg(10.0, 10.0), gda94.to_lonlat_deg(10.0, 10.0));

    // NAD27 keeps its Helmert fallback outside the grid.
    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let nad27_g = nad27.clone().with_shift_grid(Arc::clone(&g));
    assert_eq!(nad27_g.to_lonlat_deg(-100.0, 40.0), nad27.to_lonlat_deg(-100.0, 40.0));

    // A grid-shifted UTM still unwraps to its Transverse Mercator and keeps its unit.
    let utm_g = CrsModel::from_epsg(32633).unwrap().with_shift_grid(g);
    assert!(matches!(utm_g.unshifted(), CrsModel::TransverseMercator(_)));
    assert_eq!(utm_g.linear_unit_metres(), 1.0);
}
