use std::collections::BTreeMap;

use super::*;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

fn feat(geom: ZoneGeometry, props: Vec<(&str, ZoneValue)>) -> ZoneFeature {
    let mut properties = BTreeMap::new();
    for (k, v) in props {
        properties.insert(k.to_string(), v);
    }
    ZoneFeature {
        id: None,
        properties,
        geometry: geom,
        srid: None,
    }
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
fn utm_donut_center_vs_all_touched_vs_exact_fractional() {
    let (utm, affine) = utm_grid(500_000.0, 4_200_100.0, 10.0);
    // 10x10 grid covering [500_000..500_100] x [4_200_000..4_200_100] (10m pixels).
    // Outer square: [500_012..500_088] x [4_200_012..4_200_088] => 76m x 76m = 5776 m²
    // Inner hole:   [500_035..500_065] x [4_200_035..4_200_065] => 30m x 30m =  900 m²
    // Exact analytical area = 5776 - 900 = 4876 m² = 48.76 px.
    let outer = rect(500_012.0, 4_200_012.0, 500_088.0, 4_200_088.0);
    let hole = rect(500_035.0, 4_200_035.0, 500_065.0, 4_200_065.0);
    let f = feat(ZoneGeometry::Polygon(vec![outer, hole]), vec![]);

    let center = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        std::slice::from_ref(&f),
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    )
    .unwrap();
    let touched = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        std::slice::from_ref(&f),
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: true,
        },
    )
    .unwrap();
    let exact = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        std::slice::from_ref(&f),
        &utm,
        BurnMode::ExactFractional {
            attribute: None,
            num_classes: 0, // ignored when attribute is None
            class_map: None,
            max_bytes: None,
        },
    )
    .unwrap();

    let BurnedLabels::I32 { data: c_data, .. } = center else {
        panic!("expected I32");
    };
    let BurnedLabels::I32 { data: t_data, .. } = touched else {
        panic!("expected I32");
    };
    let BurnedLabels::FractionalF32 {
        data: e_data,
        classes,
        ..
    } = exact
    else {
        panic!("expected FractionalF32");
    };
    assert_eq!(classes, 1);

    // Center pixel (5, 5) is deep inside the hole -> must be 0 in all three modes!
    assert_eq!(c_data[5 * 10 + 5], 0);
    assert_eq!(t_data[5 * 10 + 5], 0);
    assert_eq!(e_data[5 * 10 + 5], 0.0);

    // all_touched must cover strictly more pixels than center-point on fractional boundaries.
    let c_sum: i32 = c_data.iter().sum();
    let t_sum: i32 = t_data.iter().sum();
    assert!(t_sum > c_sum, "all_touched ({t_sum}) should exceed center ({c_sum})");

    // ExactFractional area sum * res_x * res_y matches 4876.0 m² to < 1e-4.
    let exact_area_m2: f64 = e_data.iter().map(|&v| v as f64).sum::<f64>() * 100.0;
    assert!(
        (exact_area_m2 - 4876.0).abs() < 1e-3,
        "expected 4876.0 m², got {exact_area_m2}"
    );
}

#[test]
fn merge_modes_and_first_with_class_equal_to_background() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
    // Feature 1 covers [0..6] x [0..10] with class 0 (same as background = 0!).
    // Feature 2 covers [4..10] x [0..10] with class 5.
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(5))],
    );
    let feats = [f1, f2];

    // First: overlap [4..6] MUST stay 0 (occupied by f1), NOT overwritten by f2!
    let BurnedLabels::I32 { data: first, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &feats,
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 0,
            all_touched: false,
            merge: BurnMerge::First,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!(first[5 * 10 + 5], 0, "First must preserve class 0 over background=0");
    assert_eq!(first[5 * 10 + 8], 5);

    // Last: overlap [4..6] becomes 5.
    let BurnedLabels::I32 { data: last, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &feats,
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 0,
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!(last[5 * 10 + 5], 5);

    // MaxClassId: overlap [4..6] becomes max(0, 5) = 5.
    let BurnedLabels::I32 { data: max_id, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &feats,
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 0,
            all_touched: false,
            merge: BurnMerge::MaxClassId,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!(max_id[5 * 10 + 5], 5);

    // MinClassId: overlap [4..6] becomes min(0, 5) = 0; non-overlapping f2 is 5.
    let BurnedLabels::I32 { data: min_id, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &feats,
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 0,
            all_touched: false,
            merge: BurnMerge::MinClassId,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!(min_id[5 * 10 + 5], 0);
    assert_eq!(min_id[5 * 10 + 8], 5);
}

#[test]
fn multipolygon_and_nested_geometry_collection_share_instance_id() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
    let mp = ZoneGeometry::MultiPolygon(vec![
        vec![rect(0.0, 0.0, 2.0, 2.0)],
        vec![rect(8.0, 8.0, 10.0, 10.0)],
    ]);
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Null,
        ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Polygon(vec![rect(3.0, 3.0, 5.0, 5.0)]),
            ZoneGeometry::Point([6.5, 6.5]),
        ]),
    ]);
    let feats = [feat(mp, vec![]), feat(gc, vec![])];

    let BurnedLabels::U32 { data, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &feats,
        &utm,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    // Both MultiPolygon parts have instance ID 1.
    assert_eq!(data[9 * 10 + 1], 1);
    assert_eq!(data[10 + 9], 1);
    // Both nested GeometryCollection parts (polygon + point) have instance ID 2.
    assert_eq!(data[6 * 10 + 4], 2);
    assert_eq!(data[3 * 10 + 6], 2);
    // Uncovered pixel is 0.
    assert_eq!(data[0], 0);
}

#[test]
fn error_guards_nan_negative_allocation_singular_and_hole_preservation() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

    // 1. Singular transform rejected
    let singular = Affine2D {
        a: 0.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 0.0,
        f: 0.0,
    };
    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            singular,
            4,
            4,
            &[],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            }
        ),
        Err(ZonalError::SingularTransform)
    ));

    // 2. Oversized ExactFractional tensor rejected by AllocationLimitExceeded
    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            affine,
            100,
            100,
            &[],
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 10,
                class_map: None,
                max_bytes: Some(1024),
            }
        ),
        Err(ZonalError::AllocationLimitExceeded { .. })
    ));

    // 3. Negative class ID: allowed in ClassId (-1 ignore label), rejected in ExactFractional
    let neg_feat = feat(
        ZoneGeometry::Polygon(vec![rect(1.0, 1.0, 5.0, 5.0)]),
        vec![("cls", ZoneValue::Int(-1))],
    );
    let BurnedLabels::I32 { data: neg_out, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        std::slice::from_ref(&neg_feat),
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 0,
            all_touched: false,
            merge: BurnMerge::MaxClassId,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert_eq!(neg_out[7 * 10 + 2], -1);

    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            std::slice::from_ref(&neg_feat),
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 3,
                class_map: None,
                max_bytes: None,
            }
        ),
        Err(ZonalError::InvalidClassId { .. })
    ));

    // 4. NaN & Null attributes skipped cleanly in ClassId
    let nan_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Float(f64::NAN))],
    );
    let null_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Null)],
    );
    let BurnedLabels::I32 { data: skip_out, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &[nan_feat, null_feat],
        &utm,
        BurnMode::ClassId {
            attribute: "cls",
            class_map: None,
            background: 7,
            all_touched: false,
            merge: BurnMerge::Last,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert!(skip_out.iter().all(|&v| v == 7));

    // 5. Degenerate outer ring must NEVER promote hole ring to exterior
    let deg_outer = vec![[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]; // collinear, zero area
    let valid_hole = rect(2.0, 2.0, 8.0, 8.0);
    let hole_feat = feat(ZoneGeometry::Polygon(vec![deg_outer, valid_hole]), vec![]);
    let BurnedLabels::I32 { data: no_promo, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &[hole_feat],
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    )
    .unwrap()
    else {
        panic!();
    };
    assert!(no_promo.iter().all(|&v| v == 0));

    // 6. Non-finite input coordinate rejected with InvalidGeometry
    let bad_coord = feat(ZoneGeometry::Point([f64::NAN, 5.0]), vec![]);
    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[bad_coord],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            }
        ),
        Err(ZonalError::InvalidGeometry(_))
    ));
}

#[test]
fn burn_zone_iter_streaming_and_antimeridian() {
    let geo = CrsModel::Geographic;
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
    let p0 = CrsModel::Epsg3857.from_lonlat_deg(-179.9, -1.0);
    let p1 = CrsModel::Epsg3857.from_lonlat_deg(-178.5, 1.0);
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
        &CrsModel::Epsg3857,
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
fn empty_out_of_bounds_and_zero_dimension_burn_edge_cases() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

    // Zero width or height is rejected with BadRequest.
    for (w, h) in [(0, 4), (4, 0), (0, 0)] {
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                w,
                h,
                &[],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                }
            ),
            Err(ZonalError::BadRequest(_))
        ));
    }

    // Empty polygon, Null geometry, and completely out-of-bounds polygon leave background untouched.
    let empty_poly = feat(ZoneGeometry::Polygon(vec![]), vec![("cls", ZoneValue::Int(2))]);
    let null_geom = feat(ZoneGeometry::Null, vec![("cls", ZoneValue::Int(2))]);
    let oob_poly = feat(
        ZoneGeometry::Polygon(vec![rect(50.0, 50.0, 60.0, 60.0)]),
        vec![("cls", ZoneValue::Int(2))],
    );
    let feats = [empty_poly, null_geom, oob_poly];

    let BurnedLabels::I32 { data, .. } = burn_zones_to_grid(
        &utm,
        affine,
        8,
        8,
        &feats,
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: -9,
            all_touched: true,
        },
    )
    .unwrap()
    else {
        panic!("expected I32");
    };
    assert!(data.iter().all(|&v| v == -9));

    let BurnedLabels::FractionalF32 { data: fdata, .. } = burn_zones_to_grid(
        &utm,
        affine,
        8,
        8,
        &feats,
        &utm,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 3,
            class_map: None,
            max_bytes: None,
        },
    )
    .unwrap()
    else {
        panic!("expected FractionalF32");
    };
    assert!(fdata.iter().all(|&v| v == 0.0));
}

#[test]
fn multi_hole_polygon_and_overlapping_zones_fractional_and_instance_merge() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

    // Outer [0..10]x[0..10] (100 px) with two disjoint holes:
    // hole1: [1..3]x[1..3] (4 px), hole2: [6..9]x[6..9] (9 px) => exact area = 87.0 px.
    let multi_hole = feat(
        ZoneGeometry::Polygon(vec![
            rect(0.0, 0.0, 10.0, 10.0),
            rect(1.0, 1.0, 3.0, 3.0),
            rect(6.0, 6.0, 9.0, 9.0),
        ]),
        vec![],
    );
    let BurnedLabels::FractionalF32 { data, .. } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &[multi_hole],
        &utm,
        BurnMode::ExactFractional {
            attribute: None,
            num_classes: 1,
            class_map: None,
            max_bytes: None,
        },
    )
    .unwrap()
    else {
        panic!("expected FractionalF32");
    };
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 87.0).abs() < 1e-4, "expected 87.0 px, got {total}");
    // Centers of both holes must be 0.0 (y=10-row => hole1 y in [1..3] is rows 7..9, hole2 y in [6..9] is rows 1..4).
    assert_eq!(data[8 * 10 + 1], 0.0);
    assert_eq!(data[2 * 10 + 7], 0.0);

    // Overlapping zones on separate classes in ExactFractional accumulate independently per plane.
    let z0 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let z1 = feat(
        ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(1))],
    );
    let BurnedLabels::FractionalF32 {
        data: frac,
        classes,
        ..
    } = burn_zones_to_grid(
        &utm,
        affine,
        10,
        10,
        &[z0.clone(), z1.clone()],
        &utm,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 2,
            class_map: None,
            max_bytes: None,
        },
    )
    .unwrap()
    else {
        panic!("expected FractionalF32");
    };
    assert_eq!(classes, 2);
    // Overlap column x=4..6 has 1.0 on BOTH plane 0 and plane 1.
    assert_eq!(frac[5 * 10 + 4], 1.0);
    assert_eq!(frac[100 + 5 * 10 + 4], 1.0);

    // Overlapping zones in InstanceId: First keeps 1, Last/MaxClassId keeps 2, MinClassId keeps 1.
    for (merge, expected_overlap) in [
        (BurnMerge::First, 1u32),
        (BurnMerge::Last, 2u32),
        (BurnMerge::MaxClassId, 2u32),
        (BurnMerge::MinClassId, 1u32),
    ] {
        let BurnedLabels::U32 { data: inst, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[z0.clone(), z1.clone()],
            &utm,
            BurnMode::InstanceId {
                all_touched: false,
                merge,
            },
        )
        .unwrap()
        else {
            panic!("expected U32");
        };
        assert_eq!(inst[5 * 10 + 4], expected_overlap, "merge={merge}");
        assert_eq!(inst[5 * 10 + 1], 1, "merge={merge}");
        assert_eq!(inst[5 * 10 + 8], 2, "merge={merge}");
    }
}

fn unwrap_i32(labels: BurnedLabels) -> Vec<i32> {
    match labels {
        BurnedLabels::I32 { data, .. } => data,
        other => panic!("expected BurnedLabels::I32, got {other:?}"),
    }
}

fn unwrap_u32(labels: BurnedLabels) -> Vec<u32> {
    match labels {
        BurnedLabels::U32 { data, .. } => data,
        other => panic!("expected BurnedLabels::U32, got {other:?}"),
    }
}

fn unwrap_f32(labels: BurnedLabels) -> Vec<f32> {
    match labels {
        BurnedLabels::FractionalF32 { data, .. } => data,
        other => panic!("expected BurnedLabels::FractionalF32, got {other:?}"),
    }
}

#[test]
fn concave_l_shape_center_rasterization() {
    let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
    // 6x5 north-up grid: col c has center x = c + 0.5, row r has center y = 4.5 - r.
    // Concave L-shape: vertical stem x in [1..3], y in [0..4] + bottom arm x in [1..5], y in [0..2].
    let l_ring = vec![
        [1.0, 0.0],
        [5.0, 0.0],
        [5.0, 2.0],
        [3.0, 2.0],
        [3.0, 4.0],
        [1.0, 4.0],
        [1.0, 0.0],
    ];
    let f = feat(ZoneGeometry::Polygon(vec![l_ring]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            6,
            5,
            &[f],
            &utm,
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
        0, 0, 0, 0, 0, 0, // r=0, y=4.5
        0, 1, 1, 0, 0, 0, // r=1, y=3.5
        0, 1, 1, 0, 0, 0, // r=2, y=2.5 (concave notch at c=3,4)
        0, 1, 1, 1, 1, 0, // r=3, y=1.5
        0, 1, 1, 1, 1, 0, // r=4, y=0.5
    ];
    assert_eq!(data, expected);
}

#[test]
fn right_triangle_center_rasterization() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // 5x4 north-up grid; hypotenuse 4x + 5y = 20 => x_hi(y) = 5 - 1.25y.
    // No pixel center lies on the hypotenuse.
    let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            5,
            4,
            &[f],
            &utm,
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
        1, 0, 0, 0, 0, // r=0, y=3.5 -> x_hi=0.625
        1, 1, 0, 0, 0, // r=1, y=2.5 -> x_hi=1.875
        1, 1, 1, 0, 0, // r=2, y=1.5 -> x_hi=3.125
        1, 1, 1, 1, 0, // r=3, y=0.5 -> x_hi=4.375
    ];
    assert_eq!(data, expected);
}

#[test]
fn right_triangle_all_touched_rasterization() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            5,
            4,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: true,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected = vec![
        1, 1, 0, 0, 0, // r=0, y in [3..4] -> x_hi in [0..1.25]
        1, 1, 1, 0, 0, // r=1, y in [2..3] -> x_hi in [1.25..2.5]
        1, 1, 1, 1, 0, // r=2, y in [1..2] -> x_hi in [2.5..3.75]
        1, 1, 1, 1, 1, // r=3, y in [0..1] -> x_hi in [3.75..5.0]
    ];
    assert_eq!(data, expected);
}

#[test]
fn right_triangle_exact_fractional_coverage() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // 4x4 grid, right triangle x >= 0, y >= 0, x + y <= 4 (exact area = 8.0 px).
    let tri = vec![[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
    let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected: [f32; 16] = [
        0.5, 0.0, 0.0, 0.0,
        1.0, 0.5, 0.0, 0.0,
        1.0, 1.0, 0.5, 0.0,
        1.0, 1.0, 1.0, 0.5,
    ];
    for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "pixel {i}: expected {want}, got {got}"
        );
    }
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 8.0).abs() < 1e-5, "expected total 8.0, got {total}");
}

#[test]
fn asymmetric_hole_center_rasterization() {
    let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
    // Outer covers full 5x5 grid; off-center hole in top-left quadrant: x in [1..3], y in [3..4] (row 1, cols 1..2).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 5.0, 5.0), rect(1.0, 3.0, 3.0, 4.0)]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            5,
            5,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 3,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected = vec![
        3, 3, 3, 3, 3,
        3, 0, 0, 3, 3,
        3, 3, 3, 3, 3,
        3, 3, 3, 3, 3,
        3, 3, 3, 3, 3,
    ];
    assert_eq!(data, expected);
}

#[test]
fn asymmetric_multipolygon_exact_fractional() {
    let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
    // Part 1: top-left [0..2] x [3..5] = 4.0 px (rows 0..2, cols 0..2).
    // Part 2: bottom-right [3.5..5.0] x [0..1.5] = 2.25 px (rows 3..5, cols 3..5).
    let mp = ZoneGeometry::MultiPolygon(vec![
        vec![rect(0.0, 3.0, 2.0, 5.0)],
        vec![rect(3.5, 0.0, 5.0, 1.5)],
    ]);
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            5,
            5,
            &[feat(mp, vec![])],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    assert!((data[0] - 1.0).abs() < 1e-5);
    assert!((data[3 * 5 + 3] - 0.25).abs() < 1e-5);
    assert!((data[3 * 5 + 4] - 0.5).abs() < 1e-5);
    assert!((data[4 * 5 + 3] - 0.5).abs() < 1e-5);
    assert!((data[4 * 5 + 4] - 1.0).abs() < 1e-5);
    assert_eq!(data[2 * 5 + 2], 0.0);
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!(
        (total - 6.25).abs() < 1e-5,
        "expected total 6.25, got {total}"
    );
}

#[test]
fn clipping_partially_outside_center() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // Extends past left (x=-2) and top (y=6); inside 4x4 grid covers x in [0..2], y in [2..4] (rows 0..2, cols 0..2).
    let f = feat(ZoneGeometry::Polygon(vec![rect(-2.0, 2.0, 2.0, 6.0)]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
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
        1, 1, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert_eq!(data, expected);
}

#[test]
fn clipping_partially_outside_exact_fractional() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // Extends past right (x=6) and bottom (y=-1); clipped to [2.5..4.0] x [0.0..1.5] => 2.25 px.
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(2.5, -1.0, 6.0, 1.5)]),
        vec![],
    );
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    #[rustfmt::skip]
    let expected: [f32; 16] = [
        0.0, 0.0, 0.0,  0.0,
        0.0, 0.0, 0.0,  0.0,
        0.0, 0.0, 0.25, 0.5,
        0.0, 0.0, 0.5,  1.0,
    ];
    for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "pixel {i}: expected {want}, got {got}"
        );
    }
    let total: f64 = data.iter().map(|&v| v as f64).sum();
    assert!((total - 2.25).abs() < 1e-5, "expected 2.25, got {total}");
}

#[test]
fn oversized_polygon_covers_entire_grid_exact() {
    let (utm, affine) = utm_grid(0.0, 3.0, 1.0);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(-50.0, -50.0, 50.0, 50.0)]),
        vec![],
    );
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            3,
            &[f],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    assert_eq!(data.len(), 12);
    assert!(data.iter().all(|&v| (v - 1.0).abs() < 1e-5));
}

#[test]
fn subpixel_polygon_missed_by_center_mode() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // Lies strictly inside pixel (c=1, r=1) = [1..2] x [2..3], avoiding center (1.5, 2.5).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    assert!(data.iter().all(|&v| v == 0));
}

#[test]
fn subpixel_polygon_captured_by_all_touched() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: true,
            },
        )
        .unwrap(),
    );
    let mut expected = vec![0; 16];
    expected[4 + 1] = 1;
    assert_eq!(data, expected);
}

#[test]
fn subpixel_polygon_exact_fractional_area() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // 0.3 x 0.3 = 0.09 inside pixel (c=1, r=1).
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
        vec![],
    );
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    for (i, &v) in data.iter().enumerate() {
        let want = if i == 4 + 1 { 0.09 } else { 0.0 };
        assert!((v - want).abs() < 1e-5, "pixel {i}: expected {want}, got {v}");
    }
}

#[test]
fn geographic_point_and_line_burn_on_the_next_longitude_turn() {
    let geo = CrsModel::Geographic;
    let grid = Affine2D::from_gdal([180.0, 1.0, 0.0, 1.0, 0.0, -1.0]);
    for geom in [ZoneGeometry::Point([-179.5, 0.5]),
        ZoneGeometry::LineString(vec![[-179.75, 0.5], [-179.25, 0.5]])] {
        let labels = burn_zones_to_grid(&geo, grid, 1, 1, &[feat(geom, vec![])], &geo,
            BurnMode::Constant { fill_value: 7, background: 0, all_touched: true }).unwrap();
        assert_eq!(unwrap_i32(labels), [7]);
    }
}

#[test]
fn multipoint_burns_floor_cells() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // [0.2, 3.8] -> (c=0, r=0); [3.9, 0.1] -> (c=3, r=3).
    let f = feat(ZoneGeometry::MultiPoint(vec![[0.2, 3.8], [3.9, 0.1]]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 9,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    let mut expected = vec![0; 16];
    expected[0] = 9;
    expected[3 * 4 + 3] = 9;
    assert_eq!(data, expected);
}

#[test]
fn out_of_bounds_points_are_clipped() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let f = feat(
        ZoneGeometry::MultiPoint(vec![[-0.5, 2.0], [4.5, 2.0], [2.0, -0.1], [2.0, 4.1]]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::Constant {
                fill_value: 9,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap(),
    );
    assert!(data.iter().all(|&v| v == 0));
}

#[test]
fn linestring_diagonal_dda_rasterization() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // From (0.5, 3.5) -> pixel (0.5, 0.5) to (3.5, 0.5) -> pixel (3.5, 3.5).
    let f = feat(
        ZoneGeometry::LineString(vec![[0.5, 3.5], [3.5, 0.5]]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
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
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ];
    assert_eq!(data, expected);
}

#[test]
fn multilinestring_burns_all_segments() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    // Horizontal segment across row 0 (y=3.5) + vertical segment down col 3 (x=3.5).
    let f = feat(
        ZoneGeometry::MultiLineString(vec![
            vec![[0.2, 3.5], [2.8, 3.5]],
            vec![[3.5, 2.8], [3.5, 0.2]],
        ]),
        vec![],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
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
        0, 0, 0, 1,
        0, 0, 0, 1,
        0, 0, 0, 1,
    ];
    assert_eq!(data, expected);
}

#[test]
fn exact_fractional_rejects_non_polygon_geometries() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let non_polys = [
        ZoneGeometry::Point([1.5, 1.5]),
        ZoneGeometry::MultiPoint(vec![[1.5, 1.5]]),
        ZoneGeometry::LineString(vec![[0.5, 0.5], [3.5, 3.5]]),
        ZoneGeometry::MultiLineString(vec![vec![[0.5, 0.5], [3.5, 3.5]]]),
    ];
    for geom in non_polys {
        let res = burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[feat(geom, vec![])],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        );
        assert!(
            matches!(
                res,
                Err(ZonalError::UnsupportedGeometry {
                    mode: "ExactFractional",
                    ..
                })
            ),
            "expected UnsupportedGeometry, got {res:?}"
        );
    }
}

#[test]
fn empty_feature_slice_returns_background() {
    let (utm, affine) = utm_grid(0.0, 3.0, 1.0);
    let labels = burn_zones_to_grid(
        &utm,
        affine,
        4,
        3,
        &[],
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: -42,
            all_touched: false,
        },
    )
    .unwrap();
    assert_eq!(
        labels,
        BurnedLabels::I32 {
            data: vec![-42; 12],
            width: 4,
            height: 3,
        }
    );
}

#[test]
fn class_id_string_class_map_lookup() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let mut map = HashMap::new();
    map.insert("forest".to_string(), 10);
    map.insert("water".to_string(), 20);

    let f_forest = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]),
        vec![("landcover", ZoneValue::String("forest".into()))],
    );
    let f_water = feat(
        ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]),
        vec![("landcover", ZoneValue::String("water".into()))],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f_forest, f_water],
            &utm,
            BurnMode::ClassId {
                attribute: "landcover",
                class_map: Some(&map),
                background: -1,
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap(),
    );
    assert_eq!(data[0], 10);
    assert_eq!(data[3 * 4 + 3], 20);
    assert_eq!(data[3], -1);

    let f_unknown = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
        vec![("landcover", ZoneValue::String("urban".into()))],
    );
    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f_unknown],
            &utm,
            BurnMode::ClassId {
                attribute: "landcover",
                class_map: Some(&map),
                background: -1,
                all_touched: false,
                merge: BurnMerge::Last,
            },
        ),
        Err(ZonalError::InvalidClassId { .. })
    ));
}

#[test]
fn class_id_parses_scalar_zone_values() {
    let (utm, affine) = utm_grid(0.0, 1.0, 1.0);
    let cases = [
        (ZoneValue::Bool(true), 1),
        (ZoneValue::Bool(false), 0),
        (ZoneValue::UInt(42), 42),
        (ZoneValue::Float(3.0), 3),
        (ZoneValue::String(" -7 ".into()), -7),
    ];
    for (val, expected) in cases {
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
            vec![("cls", val)],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                1,
                1,
                &[f],
                &utm,
                BurnMode::ClassId {
                    attribute: "cls",
                    class_map: None,
                    background: 99,
                    all_touched: false,
                    merge: BurnMerge::Last,
                },
            )
            .unwrap(),
        );
        assert_eq!(data[0], expected);
    }

    let frac_feat = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
        vec![("cls", ZoneValue::Float(1.5))],
    );
    assert!(matches!(
        burn_zones_to_grid(
            &utm,
            affine,
            1,
            1,
            &[frac_feat],
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 99,
                all_touched: false,
                merge: BurnMerge::Last,
            },
        ),
        Err(ZonalError::InvalidClassId { .. })
    ));
}

#[test]
fn exact_fractional_same_class_overlap_clamps_to_one() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 3.0, 4.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(1.0, 0.0, 4.0, 4.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let data = unwrap_f32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f1, f2],
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap(),
    );
    assert!(
        data.iter().all(|&v| (v - 1.0).abs() < 1e-5),
        "overlapping same-class polygons must clamp to 1.0, got {data:?}"
    );
}

#[test]
fn exact_fractional_rejects_zero_num_classes_with_attribute() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let res = burn_zones_to_grid(
        &utm,
        affine,
        4,
        4,
        &[],
        &utm,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 0,
            class_map: None,
            max_bytes: None,
        },
    );
    assert!(matches!(res, Err(ZonalError::BadRequest(_))));
}

#[test]
fn exact_fractional_rejects_out_of_range_class_index() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let f = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]),
        vec![("cls", ZoneValue::Int(3))],
    );
    let res = burn_zones_to_grid(
        &utm,
        affine,
        4,
        4,
        &[f],
        &utm,
        BurnMode::ExactFractional {
            attribute: Some("cls"),
            num_classes: 3,
            class_map: None,
            max_bytes: None,
        },
    );
    assert!(matches!(
        res,
        Err(ZonalError::InvalidClassId { num_classes: 3, .. })
    ));
}

#[test]
fn instance_id_skips_null_geometry_without_incrementing() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let feats = [
        feat(ZoneGeometry::Null, vec![]),
        feat(ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]), vec![]),
        feat(ZoneGeometry::Null, vec![]),
        feat(ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]), vec![]),
    ];
    let data = unwrap_u32(
        burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &feats,
            &utm,
            BurnMode::InstanceId {
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap(),
    );
    assert_eq!(data[0], 1);
    assert_eq!(data[3 * 4 + 3], 2);
    assert_eq!(data[3], 0);
}

#[test]
fn occupied_bits_multi_word_first_merge() {
    let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
    // Feature 1 covers bottom rows (idx 70..100, in word 1 of OccupiedBits) with class 0 == background.
    // Feature 2 covers the entire grid with class 5.
    let f1 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 3.0)]),
        vec![("cls", ZoneValue::Int(0))],
    );
    let f2 = feat(
        ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
        vec![("cls", ZoneValue::Int(5))],
    );
    let data = unwrap_i32(
        burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[f1, f2],
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::First,
            },
        )
        .unwrap(),
    );
    // Row 8, col 5 -> idx = 85 (> 64) must stay 0 (first feature).
    assert_eq!(data[8 * 10 + 5], 0);
    // Row 2, col 5 -> idx = 25 (only covered by f2) must be 5.
    assert_eq!(data[2 * 10 + 5], 5);
}

#[test]
fn geometry_collection_exceeding_max_depth_rejected() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let mut g = ZoneGeometry::Point([1.5, 1.5]);
    for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
        g = ZoneGeometry::GeometryCollection(vec![g]);
    }
    let res = burn_zones_to_grid(
        &utm,
        affine,
        4,
        4,
        &[feat(g, vec![])],
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    );
    assert!(matches!(res, Err(ZonalError::InvalidGeometry(_))));
}

#[test]
fn geometry_collection_exceeding_max_leaves_rejected() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let leaves: Vec<ZoneGeometry> = (0..=MAX_GEOM_COLLECTION_LEAVES)
        .map(|_| ZoneGeometry::Point([1.5, 1.5]))
        .collect();
    let g = ZoneGeometry::GeometryCollection(leaves);
    let res = burn_zones_to_grid(
        &utm,
        affine,
        4,
        4,
        &[feat(g, vec![])],
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    );
    assert!(matches!(res, Err(ZonalError::InvalidGeometry(_))));
}

#[test]
fn burn_zone_iter_propagates_stream_error() {
    let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
    let iter = vec![
        Ok(feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]),
            vec![],
        )),
        Err(ZonalError::BadRequest("upstream failure".into())),
    ];
    let res = burn_zone_iter_to_grid(
        &utm,
        affine,
        4,
        4,
        iter,
        &utm,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    );
    assert!(matches!(res, Err(ZonalError::BadRequest(_))));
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
    let f = feat(ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 1.0)]), vec![]);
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
    let f = feat(ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 3.0)]), vec![]);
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
            let (lon, lat) = utm.to_lonlat_deg(x, y);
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
            &CrsModel::Geographic,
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
    let geo = CrsModel::Geographic;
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
    let (mx, my) = CrsModel::Epsg3857.from_lonlat_deg(2.5, 1.5);
    let f = feat(ZoneGeometry::Point([mx, my]), vec![]);
    let data = unwrap_i32(
        burn_zones_to_grid(
            &geo,
            affine,
            4,
            4,
            &[f],
            &CrsModel::Epsg3857,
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
