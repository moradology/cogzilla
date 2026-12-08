use super::{GeoidGrid, ShiftGrid, VerticalDatum, metres_to_degrees};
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

/// Constant-offset point grid of `w`×`h` nodes.
fn flat(west: f64, north: f64, step: f64, w: usize, h: usize, d: (f64, f64)) -> ShiftGrid {
    ShiftGrid::new(west, north, step, step, w, h, true, vec![d.0; w * h], vec![d.1; w * h]).unwrap()
}

#[test]
fn finest_covering_subgrid_wins_then_parent() {
    let parent = flat(0.0, 10.0, 1.0, 11, 11, (1e-4, 1e-4));
    let child = flat(2.0, 8.0, 0.25, 9, 9, (2e-4, 2e-4));
    let mut grandchild_vals = vec![3e-4; 25];
    grandchild_vals[12] = f64::NAN; // centre node
    let grandchild =
        ShiftGrid::new(3.0, 7.0, 0.125, 0.125, 5, 5, true, grandchild_vals.clone(), grandchild_vals).unwrap();
    let g = parent.clone().with_subgrids([child.with_subgrids([grandchild])]);
    assert_eq!(g.subgrid_count(), 2);
    assert_ne!(g, parent);
    assert_eq!(g.sample(3.05, 6.95), Some((3e-4, 3e-4))); // grandchild
    assert_eq!(g.sample(3.25, 6.75), Some((2e-4, 2e-4))); // grandchild hole -> child
    assert_eq!(g.sample(2.5, 6.5), Some((2e-4, 2e-4))); // child only
    assert_eq!(g.sample(9.0, 1.0), Some((1e-4, 1e-4))); // parent only
    assert!(g.sample(11.0, 1.0).is_none());
    // Round trip through every level to 1e-12 rad.
    for (lon, lat) in [(3.05, 6.95), (2.5, 6.5), (9.0, 1.0)] {
        let (x, y) = g.forward(lon, lat).unwrap();
        let (bl, bt) = g.inverse(x, y).unwrap();
        assert!((bl - lon).to_radians().abs() < 1e-12 && (bt - lat).to_radians().abs() < 1e-12);
    }
}

#[test]
fn disjoint_sibling_grids_invert_in_their_own_domain() {
    let a = flat(0.0, 10.0, 1.0, 4, 4, (1e-3, 0.0));
    let b = flat(50.0, 10.0, 0.5, 4, 4, (-1e-3, 2e-3));
    let g = a.with_subgrids([b]);
    let (x, y) = g.forward(51.0, 9.0).unwrap();
    assert_eq!((x, y), (51.0 - 1e-3, 9.0 + 2e-3));
    let (bl, bt) = g.inverse(x, y).unwrap();
    assert!((bl - 51.0).abs() < 1e-12 && (bt - 9.0).abs() < 1e-12);
}

#[test]
fn metre_offsets_follow_grs80_radii() {
    // 1 m east / north at 45° on GRS80, from closed-form radii.
    let (a, e2) = (6_378_137.0f64, 0.006_694_380_022_900_787f64);
    let s2 = 45f64.to_radians().sin().powi(2);
    let n = a / (1.0 - e2 * s2).sqrt();
    let m = a * (1.0 - e2) / (1.0 - e2 * s2).powf(1.5);
    let (dlon, dlat) = metres_to_degrees(45.0, 1.0, 1.0);
    assert!((dlon - (1.0 / (n * 45f64.to_radians().cos())).to_degrees()).abs() < 1e-18);
    assert!((dlat - (1.0 / m).to_degrees()).abs() < 1e-18);
    // A metre grid shifts the point by the converted offsets (< 0.1 mm error).
    let g = ShiftGrid::from_metres(44.0, 46.0, 1.0, 1.0, 3, 3, true, vec![10.0; 9], vec![-20.0; 9]).unwrap();
    let (lon, lat) = g.forward(45.0, 45.0).unwrap();
    let back_e = (lon - 45.0).to_radians() * n * 45f64.to_radians().cos();
    let back_n = (lat - 45.0).to_radians() * m;
    assert!((back_e - 10.0).abs() < 1e-4 && (back_n + 20.0).abs() < 1e-4, "{back_e} {back_n}");
}

#[test]
fn geoid_grid_wraps_0_360_and_interpolates() {
    // Nodes every 90° from 0 to 270 (periodic), N = lon/10 + lat.
    let vals: Vec<f64> = (0..3).flat_map(|r| (0..4).map(move |c| f64::from(c * 9) + f64::from(10 - 10 * r))).collect();
    let g = GeoidGrid::new(0.0, 10.0, 90.0, 10.0, 4, 3, true, vals).unwrap();
    assert!((g.undulation(45.0, 5.0).unwrap() - (4.5 + 5.0)).abs() < 1e-12);
    assert_eq!(g.undulation(-90.0, 0.0), g.undulation(270.0, 0.0));
    // Across the seam: halfway between 270 (27) and 360 = 0 (0).
    assert!((g.undulation(-45.0, 0.0).unwrap() - 13.5).abs() < 1e-12);
    assert!(g.undulation(0.0, 30.0).is_none());
    let fine = GeoidGrid::new(10.0, 5.0, 1.0, 1.0, 2, 2, true, vec![100.0; 4]).unwrap();
    assert_eq!(g.with_subgrids([fine]).undulation(10.5, 4.5), Some(100.0));
}

#[test]
fn vertical_datum_names() {
    for name in VerticalDatum::NAMES {
        assert_eq!(VerticalDatum::parse(name).unwrap().as_str(), name);
    }
    assert_eq!(VerticalDatum::parse("EGM2008"), Some(VerticalDatum::Egm2008));
    assert!(VerticalDatum::parse("egm84").is_none());
    assert_eq!(VerticalDatum::from_vertical_epsg(3855), Some(VerticalDatum::Egm2008));
    assert!(VerticalDatum::Ellipsoid.grid_name().is_none());
}


#[test]
fn inverse_crosses_from_child_into_parent() {
    // Same constant shift in parent and child: a parent point just west of the child maps
    // inside the child, and the inverse must step back out into the parent.
    let parent = flat(0.0, 10.0, 1.0, 11, 11, (1e-3, 0.0));
    let child = flat(2.0, 8.0, 0.25, 9, 9, (1e-3, 0.0));
    let g = parent.with_subgrids([child]);
    let (x, y) = g.forward(1.9995, 7.0).unwrap();
    assert!((x - 2.0005).abs() < 1e-12);
    let (bl, bt) = g.inverse(x, y).unwrap();
    assert!((bl - 1.9995).abs() < 1e-12 && (bt - 7.0).abs() < 1e-12, "{bl},{bt}");
}

#[test]
fn strict_grid_model_has_no_fallback() {
    let g = Arc::new(flat(0.0, 10.0, 1.0, 11, 11, (1e-3, 0.0)));
    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let lax = nad27.clone().with_shift_grid(Arc::clone(&g));
    let strict = nad27.clone().with_strict_shift_grid(g);
    assert_eq!(strict.to_lonlat_deg(5.0, 5.0), lax.to_lonlat_deg(5.0, 5.0));
    assert_eq!(lax.to_lonlat_deg(-100.0, 40.0), nad27.to_lonlat_deg(-100.0, 40.0));
    let (lon, lat) = strict.to_lonlat_deg(-100.0, 40.0);
    assert!(lon.is_nan() && lat.is_nan());
    assert!(strict.from_lonlat_deg(-100.0, 40.0).0.is_nan());
}

#[test]
fn datum_codes_from_epsg_definitions() {
    use crate::geodetic_datum_epsg as d;
    assert_eq!(d(26723), Some(6267)); // NAD27 UTM 23N
    assert_eq!(d(32118), None); // NAD83 New York Long Island: never NAD27
    assert_eq!(d(28355), Some(6283));
    assert_eq!(d(21781), Some(6149));
    assert_eq!(d(2056), Some(6150)); // CH1903+, not CH1903
}
