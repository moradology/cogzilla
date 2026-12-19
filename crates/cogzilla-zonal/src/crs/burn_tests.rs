use std::collections::BTreeMap;

use std::collections::HashMap;

use cogzilla_raster::Affine2D;
use exactcover::{ZoneGeometry, ZoneValue};

use crate::zone_types::ZoneFeature;

use super::super::{BurnMode, BurnedLabels};

use super::super::{burn_zone_iter_to_grid, burn_zones_to_grid};
use cogzilla_proj::CrsModel;

fn unwrap_i32(labels: BurnedLabels) -> Vec<i32> {
    match labels {
        BurnedLabels::I32 { data, .. } => data,
        other => panic!("expected BurnedLabels::I32, got {other:?}"),
    }
}

fn unwrap_f32(labels: BurnedLabels) -> Vec<f32> {
    match labels {
        BurnedLabels::FractionalF32 { data, .. } => data,
        other => panic!("expected BurnedLabels::FractionalF32, got {other:?}"),
    }
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

fn feat(geom: ZoneGeometry, props: Vec<(&str, ZoneValue)>) -> ZoneFeature {
    let mut properties = BTreeMap::new();
    for (k, v) in props {
        properties.insert(k.to_string(), v);
    }
    let mut f = ZoneFeature::new(geom);
    f.properties = properties;
    f
}

fn utm_grid(x0: f64, y_top: f64, res: f64) -> (CrsModel, Affine2D) {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let affine = Affine2D {
        a: res,
        b: 0.0,
        c: x0,
        d: 0.0,
        e: -res,
        f: y_top,
    };
    (crs, affine)
}

#[test]
fn burn_zone_iter_streaming_and_antimeridian() {
    let geo = CrsModel::WGS84;
    // Grid spanning [178..182] x [-2..2] (crosses +180 antimeridian)
    let affine = Affine2D {
        a: 0.5,
        b: 0.0,
        c: 178.0,
        d: 0.0,
        e: -0.5,
        f: 2.0,
    };
    // Feature encoded on the western side [-180..-178.5] x [-1..1], shifting +360 into [180..181.5]
    let f_west = feat(
        ZoneGeometry::Polygon(vec![rect(-180.0, -1.0, -178.5, 1.0)]),
        vec![("cls", ZoneValue::String("water".into()))],
    );
    let mut class_map = HashMap::new();
    class_map.insert("water".to_string(), 1usize);

    let iter = vec![Ok(f_west)].into_iter();
    let BurnedLabels::FractionalF32 {
        data: geo_data,
        classes: geo_classes,
        width,
        height,
    } = burn_zone_iter_to_grid(
        &geo,
        affine,
        8,
        8,
        iter,
        &geo,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 2,
            class_map: Some(&class_map),
            max_bytes: None,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!((geo_classes, width, height), (2, 8, 8));
    // 1.5 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 12.0 px on class plane 1
    let geo_plane1_sum: f32 = geo_data[64..].iter().sum();
    assert!(
        (geo_plane1_sum as f64 - 12.0).abs() < 1e-3,
        "expected 12.0 px on same-CRS antimeridian plane 1, got {geo_plane1_sum}"
    );

    // Actual geographic antimeridian test: source in EPSG:3857 polygon at [-180..-178.5] lon
    let p0 = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(-179.9, -1.0);
    let p1 = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(-178.5, 1.0);
    let f_merc = feat(
        ZoneGeometry::Polygon(vec![rect(p0.0, p0.1, p1.0, p1.1)]),
        vec![("cls", ZoneValue::String("water".into()))],
    );
    let BurnedLabels::FractionalF32 { data, classes, .. } = burn_zone_iter_to_grid(
        &geo,
        affine,
        8,
        8,
        vec![Ok(f_merc)],
        &CrsModel::WEB_MERCATOR,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 2,
            class_map: Some(&class_map),
            max_bytes: None,
        },
    )
    .unwrap() else {
        panic!();
    };
    assert_eq!(classes, 2);
    let plane0_sum: f32 = data[..64].iter().sum();
    let plane1_sum: f32 = data[64..].iter().sum();
    assert_eq!(plane0_sum, 0.0);
    // 1.4 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 11.2 px
    assert!(
        (plane1_sum as f64 - 11.2).abs() < 0.25,
        "expected ~11.2 px on antimeridian plane 1, got {plane1_sum}"
    );
}

#[test]
fn geographic_point_and_line_burn_on_the_next_longitude_turn() {
    let geo = CrsModel::WGS84;
    let grid = Affine2D::from_gdal([180.0, 1.0, 0.0, 1.0, 0.0, -1.0]);
    for geom in [
        ZoneGeometry::Point([-179.5, 0.5]),
        ZoneGeometry::LineString(vec![[-179.75, 0.5], [-179.25, 0.5]]),
    ] {
        let labels = burn_zones_to_grid(
            &geo,
            grid,
            1,
            1,
            &[feat(geom, vec![])],
            &geo,
            BurnMode::Constant {
                fill_value: 7,
                background: 0,
                all_touched: true,
            },
        )
        .unwrap();
        assert_eq!(unwrap_i32(labels), [7]);
    }
}

#[test]
fn non_square_pixel_affine_exact_fractional() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    // Anisotropic pixels: 2m wide (a=2.0), 5m tall (e=-5.0), origin (100, 1020), 5x4 grid.
    let affine = Affine2D {
        a: 2.0,
        b: 0.0,
        c: 100.0,
        d: 0.0,
        e: -5.0,
        f: 1020.0,
    };
    // Polygon [101..107] x [1002.5..1017.5] maps to pixel box [0.5..3.5] x [0.5..3.5] => 9.0 px.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(101.0, 1002.5, 107.0, 1017.5)]),
        vec![],
    );
    let data = unwrap_f32(
        burn_zones_to_grid(
            &crs,
            affine,
            5,
            4,
            &[f],
            &crs,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    assert!((data[0] - 0.25).abs() < 1e-5); // corner (0,0)
    assert!((data[1] - 0.5).abs() < 1e-5); // top edge (1,0)
    assert!((data[5 + 1] - 1.0).abs() < 1e-5); // interior (1,1)
    assert_eq!(data[4], 0.0); // col 4 untouched
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 9.0).abs() < 1e-5, "expected 9.0 px, got {total}");
}

#[test]
fn south_up_affine_rasterization() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    // South-up grid: e = +1.0, so world y increases with pixel row index.
    let affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };
    // Polygon [0..2] x [0..1] must land on row 0 (cols 0..2), NOT row 3.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 1.0)]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &crs,
            affine,
            4,
            4,
            &[f],
            &crs,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn rotated_affine_rasterization() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    // Axis-swapped affine: world_x = py, world_y = px.
    let affine = Affine2D {
        a: 0.0,
        b: 1.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };
    // World [0..1] x [0..3] => pixel py in [0..1], px in [0..3] => row 0, cols 0..3.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 3.0)]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &crs,
            affine,
            4,
            4,
            &[f],
            &crs,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 1, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn cross_crs_geographic_to_utm_exact_fractional() {
    let (utm, affine) = utm_grid(500_000.0, 4_200_100.0, 10.0);
    // Interior 60m x 60m UTM square [500_020..500_080] x [4_200_020..4_200_080] = 36.0 px.
    let corners_utm = [
        (500_020.0, 4_200_020.0),
        (500_080.0, 4_200_020.0),
        (500_080.0, 4_200_080.0),
        (500_020.0, 4_200_080.0),
        (500_020.0, 4_200_020.0),
    ];
    let ring_ll: Vec<[f64; 2]> = corners_utm
        .iter()
        .map(|&(x, y)| {
            let (lon, lat) = utm.to_lonlat_deg_raw(x, y);
            [lon, lat]
        })
        .collect();
    let f = feat(ZoneGeometry::Polygon(vec![ring_ll]), vec![]);
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[f],
            &CrsModel::WGS84,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!(
        (total - 36.0).abs() < 0.05,
        "expected ~36.0 px for 60m x 60m reprojected square, got {total}"
    );
    assert!((data[5 * 10 + 5] - 1.0).abs() < 1e-4);
    assert_eq!(data[0], 0.0);
}

#[test]
fn cross_crs_mercator_point_to_geographic_grid() {
    let geo = CrsModel::WGS84;
    // 4x4 geographic grid spanning lon [0..4], lat [0..4] (1 deg pixels, north-up).
    let affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 4.0,
    };
    // Point at lon=2.5, lat=1.5 => col=2, row=2 in geographic grid.
    let (mx, my) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(2.5, 1.5);
    let f = feat(ZoneGeometry::Point([mx, my]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &geo,
            affine,
            4,
            4,
            &[f],
            &CrsModel::WEB_MERCATOR,
            BurnMode::Constant {
                fill_value: 7,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    let mut expected = vec![0; 16];
    expected[2 * 4 + 2] = 7;
    assert_eq!(data, expected);
}
