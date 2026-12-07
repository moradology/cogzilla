use super::*;
use crate::zone_types::{ZoneGeometry, ZoneValue};
use serde_json::json;

#[test]
fn empty_mask_and_null_zone_geometry() {
    let empty = PolygonMask::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.vertex_count(), 0);
    assert!(!empty.contains(0.0, 0.0));
    assert!(empty.bbox_in_crs(&cogzilla_proj::CrsModel::Geographic).is_none());
    assert!(empty.check_work_budget(1_000_000).is_ok());

    let (m_null, bbox_null) =
        PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Null, None).unwrap();
    assert!(m_null.is_empty());
    assert_eq!(bbox_null, [0.0, 0.0, 0.0, 0.0]);

    let (m_gc, _) = PolygonMask::from_zone_geometry_in_crs(
        &ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Null]),
        None,
    )
    .unwrap();
    assert!(m_gc.is_empty());
}

#[test]
fn polygon_with_hole_multipolygon_contains_and_work_budget() {
    // Outer [0..10] x [0..10] with inner hole [3..7] x [3..7]
    let donut = json!({
        "type": "Polygon",
        "coordinates": [
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&donut).unwrap();
    assert!(!mask.is_empty());
    assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
    assert_eq!(mask.vertex_count(), 10);
    assert!(mask.contains(1.5, 1.5), "inside outer ring");
    assert!(mask.contains(8.5, 8.5), "inside outer ring");
    assert!(!mask.contains(5.0, 5.0), "inside hole must be excluded");
    assert!(!mask.contains(-1.0, 5.0), "out of bounds must be excluded");
    assert!(!mask.contains(15.0, 15.0), "out of bounds must be excluded");

    // MultiPolygon with two disjoint squares
    let mp = json!({
        "type": "MultiPolygon",
        "coordinates": [
            [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]],
            [[[8.0, 8.0], [10.0, 8.0], [10.0, 10.0], [8.0, 10.0], [8.0, 8.0]]]
        ]
    });
    let (mp_mask, mp_bbox) = PolygonMask::from_geojson(&mp).unwrap();
    assert_eq!(mp_bbox, [0.0, 0.0, 10.0, 10.0]);
    assert!(mp_mask.contains(1.0, 1.0));
    assert!(mp_mask.contains(9.0, 9.0));
    assert!(!mp_mask.contains(5.0, 5.0));

    // Work budget guard
    assert!(mask.check_work_budget(1_000).is_ok());
    assert!(mask.check_work_budget(30_000_000).is_err());
}

#[test]
fn geojson_validation_errors_and_legacy_crs_extraction() {
    // Degenerate / empty polygons and collections are rejected
    assert!(
        PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]]
        }))
        .is_err()
    );
    assert!(
        PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 1.0]]]
        }))
        .is_err()
    );
    assert!(
        PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection",
            "features": []
        }))
        .is_err()
    );
    // Projected coordinates without CRS are rejected with helpful error
    assert!(
        PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [500_000.0, 4_200_000.0]
        }))
        .is_err()
    );
    // Unsupported geometry type
    assert!(
        PolygonMask::from_geojson(&json!({
            "type": "CurvePolygon",
            "coordinates": []
        }))
        .is_err()
    );
    // Deeply nested GeometryCollection exceeds MAX_GEOM_COLLECTION_DEPTH
    let mut nested = json!({"type": "Point", "coordinates": [1.0, 2.0]});
    for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
        nested = json!({"type": "GeometryCollection", "geometries": [nested]});
    }
    assert!(PolygonMask::from_geojson(&nested).is_err());

    // Legacy GeoJSON CRS extraction
    assert!(extract_geojson_crs(&json!({"type": "Point"})).unwrap().is_none());
    assert!(extract_geojson_crs(&json!({"type": "Point", "crs": null})).unwrap().is_none());
    assert!(
        extract_geojson_crs(&json!({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [500_000.0, 4_200_000.0],
                "crs": { "type": "name", "properties": { "name": "EPSG:32610" } }
            }
        }))
        .unwrap()
        .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({
            "crs": { "type": "EPSG", "properties": { "code": 3857 } }
        }))
        .unwrap()
        .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({
            "crs": { "type": "EPSG", "properties": { "code": "4326" } }
        }))
        .unwrap()
        .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({
            "crs": { "type": "link", "properties": { "href": "http://example.test" } }
        }))
        .is_err()
    );
}

#[test]
fn zone_value_and_geometry_to_geojson_conversions() {
    assert_eq!(zone_value_to_json(&ZoneValue::Null), json!(null));
    assert_eq!(zone_value_to_json(&ZoneValue::Bool(true)), json!(true));
    assert_eq!(zone_value_to_json(&ZoneValue::Int(-7)), json!(-7));
    assert_eq!(zone_value_to_json(&ZoneValue::UInt(42)), json!(42));
    assert_eq!(zone_value_to_json(&ZoneValue::Float(1.5)), json!(1.5));
    assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::NAN)), json!(null));
    assert_eq!(zone_value_to_json(&ZoneValue::String("forest".into())), json!("forest"));
    assert_eq!(zone_value_to_json(&ZoneValue::Json(r#"{"a":1}"#.into())), json!({"a": 1}));
    assert_eq!(zone_value_to_json(&ZoneValue::Json("not-json".into())), json!("not-json"));

    assert_eq!(zone_geometry_to_geojson(&ZoneGeometry::Null, None), json!(null));
    assert_eq!(
        zone_geometry_to_geojson(&ZoneGeometry::Point([1.0, 2.0]), None),
        json!({"type": "Point", "coordinates": [1.0, 2.0]})
    );
    let gc = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
        ZoneGeometry::MultiPoint(vec![[2.0, 3.0]]),
    ]);
    let gc_json = zone_geometry_to_geojson(&gc, None);
    assert_eq!(gc_json["type"], "GeometryCollection");
    assert_eq!(gc_json["geometries"][0]["type"], "LineString");
    assert_eq!(gc_json["geometries"][1]["type"], "MultiPoint");
}

fn web_mercator_xy(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0;
    let x = R * lon_deg.to_radians();
    let y = R * (std::f64::consts::FRAC_PI_4 + lat_deg.to_radians() / 2.0).tan().ln();
    (x, y)
}

#[test]
fn polygon_with_multiple_holes_excludes_each_hole() {
    let poly = json!({
        "type": "Polygon",
        "coordinates": [
            [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            [[2.0, 2.0], [4.0, 2.0], [4.0, 8.0], [2.0, 8.0], [2.0, 2.0]],
            [[8.0, 2.0], [10.0, 2.0], [10.0, 8.0], [8.0, 8.0], [8.0, 2.0]]
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
    assert_eq!(bbox, [0.0, 0.0, 12.0, 10.0]);
    assert!(mask.contains(1.0, 5.0), "left margin inside outer ring");
    assert!(mask.contains(6.0, 5.0), "bridge between holes is inside");
    assert!(mask.contains(11.0, 5.0), "right margin inside outer ring");
    assert!(!mask.contains(3.0, 5.0), "first hole must be excluded");
    assert!(!mask.contains(9.0, 5.0), "second hole must be excluded");
    assert!(!mask.contains(-0.5, 5.0), "outside outer ring");
}

#[test]
fn polygon_unclosed_ring_closes_implicit_edge() {
    let unclosed = json!({
        "type": "Polygon",
        "coordinates": [
            [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&unclosed).unwrap();
    assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
    assert_eq!(mask.vertex_count(), 4);
    assert!(mask.contains(2.0, 2.0));
    assert!(!mask.contains(5.0, 2.0));
}

#[test]
fn multipolygon_nested_island_in_hole() {
    let island_in_hole = json!({
        "type": "MultiPolygon",
        "coordinates": [
            [
                [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]],
                [[4.0, 4.0], [16.0, 4.0], [16.0, 16.0], [4.0, 16.0], [4.0, 4.0]]
            ],
            [
                [[8.0, 8.0], [12.0, 8.0], [12.0, 12.0], [8.0, 12.0], [8.0, 8.0]]
            ]
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&island_in_hole).unwrap();
    assert_eq!(bbox, [0.0, 0.0, 20.0, 20.0]);
    assert!(mask.contains(2.0, 2.0), "inside outer ring");
    assert!(!mask.contains(6.0, 6.0), "inside hole moat outside island");
    assert!(mask.contains(10.0, 10.0), "inside island nested in hole");
    assert!(!mask.contains(25.0, 10.0), "outside outer ring");
}

#[test]
fn multipolygon_disjoint_parts_union_bbox() {
    let mp = json!({
        "type": "MultiPolygon",
        "coordinates": [
            [[[-10.0, -5.0], [-5.0, -5.0], [-5.0, -1.0], [-10.0, -1.0], [-10.0, -5.0]]],
            [[[5.0, 1.0], [10.0, 1.0], [10.0, 5.0], [5.0, 5.0], [5.0, 1.0]]]
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&mp).unwrap();
    assert_eq!(bbox, [-10.0, -5.0, 10.0, 5.0]);
    assert!(mask.contains(-7.5, -3.0));
    assert!(mask.contains(7.5, 3.0));
    assert!(!mask.contains(0.0, 0.0));
}

#[test]
fn feature_extracts_polygon_geometry() {
    let feature = json!({
        "type": "Feature",
        "properties": { "name": "parcel-1" },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[1.0, 2.0], [5.0, 2.0], [5.0, 6.0], [1.0, 6.0], [1.0, 2.0]]]
        }
    });
    let (mask, bbox) = PolygonMask::from_geojson(&feature).unwrap();
    assert_eq!(bbox, [1.0, 2.0, 5.0, 6.0]);
    assert_eq!(mask.polygons.len(), 1);
    assert!(mask.contains(3.0, 4.0));
    assert!(!mask.contains(0.5, 4.0));
}

#[test]
fn feature_collection_merges_multiple_features() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
                }
            },
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[6.0, 6.0], [8.0, 6.0], [8.0, 8.0], [6.0, 8.0], [6.0, 6.0]]]
                }
            }
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&fc).unwrap();
    assert_eq!(mask.polygons.len(), 2);
    assert_eq!(bbox, [0.0, 0.0, 8.0, 8.0]);
    assert!(mask.contains(1.0, 1.0));
    assert!(mask.contains(7.0, 7.0));
    assert!(!mask.contains(4.0, 4.0));
}

#[test]
fn geometry_collection_flattens_nested_mixed_geometries() {
    let gc = json!({
        "type": "GeometryCollection",
        "geometries": [
            {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
            },
            {
                "type": "GeometryCollection",
                "geometries": [
                    { "type": "LineString", "coordinates": [[5.0, 5.0], [7.0, 7.0]] },
                    { "type": "Point", "coordinates": [10.0, -2.0] }
                ]
            }
        ]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&gc).unwrap();
    assert_eq!(mask.polygons.len(), 1);
    assert_eq!(mask.lines.len(), 1);
    assert_eq!(mask.points.len(), 1);
    assert_eq!(bbox, [0.0, -2.0, 10.0, 7.0]);
    assert!(mask.contains(2.0, 2.0));
    assert!(!mask.contains(10.0, -2.0));
}

#[test]
fn geometry_collection_at_exact_max_depth_succeeds() {
    let mut nested = json!({ "type": "Point", "coordinates": [1.0, 2.0] });
    for _ in 0..MAX_GEOM_COLLECTION_DEPTH {
        nested = json!({ "type": "GeometryCollection", "geometries": [nested] });
    }
    let (mask, bbox) = PolygonMask::from_geojson(&nested).unwrap();
    assert_eq!(mask.points, vec![(1.0, 2.0)]);
    assert_eq!(bbox, [1.0, 2.0, 1.0, 2.0]);
}

#[test]
fn concave_l_shaped_polygon_contains() {
    let l_shape = json!({
        "type": "Polygon",
        "coordinates": [[
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 4.0],
            [4.0, 4.0],
            [4.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0]
        ]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&l_shape).unwrap();
    assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
    assert!(mask.contains(2.0, 2.0), "junction corner");
    assert!(mask.contains(8.0, 2.0), "horizontal arm");
    assert!(mask.contains(2.0, 8.0), "vertical arm");
    assert!(!mask.contains(7.0, 7.0), "concave notch inside bbox");
    assert!(!mask.contains(-1.0, 5.0), "outside bbox");
}

#[test]
fn concave_u_shaped_polygon_contains() {
    let u_shape = json!({
        "type": "Polygon",
        "coordinates": [[
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [7.0, 10.0],
            [7.0, 3.0],
            [3.0, 3.0],
            [3.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0]
        ]]
    });
    let (mask, _) = PolygonMask::from_geojson(&u_shape).unwrap();
    assert!(mask.contains(1.5, 7.0), "left pillar");
    assert!(mask.contains(8.5, 7.0), "right pillar");
    assert!(mask.contains(5.0, 1.5), "bottom base");
    assert!(!mask.contains(5.0, 7.0), "interior bay must be excluded");
}

#[test]
fn antimeridian_0_to_360_longitude_polygon() {
    let crossing = json!({
        "type": "Polygon",
        "coordinates": [[[175.0, -10.0], [185.0, -10.0], [185.0, 10.0], [175.0, 10.0], [175.0, -10.0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&crossing).unwrap();
    assert_eq!(bbox, [175.0, -10.0, 185.0, 10.0]);
    assert!(mask.contains(180.0, 0.0));
    assert!(mask.contains(184.5, 5.0));
    assert!(!mask.contains(174.5, 0.0));
    assert!(!mask.contains(185.5, 0.0));
}

#[test]
fn negative_360_longitude_boundary_accepted() {
    let poly = json!({
        "type": "Polygon",
        "coordinates": [[[-360.0, -90.0], [-350.0, -90.0], [-350.0, -80.0], [-360.0, -80.0], [-360.0, -90.0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
    assert_eq!(bbox, [-360.0, -90.0, -350.0, -80.0]);
    assert!(mask.contains(-355.0, -85.0));
}

#[test]
fn wgs84_longitude_exceeding_360_rejected() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": [360.1, 0.0]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
}

#[test]
fn wgs84_latitude_exceeding_90_rejected() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": [0.0, 90.1]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
}

#[test]
fn polygon_3d_coordinates_ignore_elevation() {
    let poly_3d = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0, 100.0], [4.0, 0.0, 200.0], [4.0, 4.0, 300.0], [0.0, 4.0, 400.0], [0.0, 0.0, 100.0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&poly_3d).unwrap();
    assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
    assert!(mask.contains(2.0, 2.0));
}

#[test]
fn point_populates_points_without_polygon_containment() {
    let (mask, bbox) = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": [12.5, -3.5]
    }))
    .unwrap();
    assert!(!mask.is_empty());
    assert_eq!(mask.points, vec![(12.5, -3.5)]);
    assert_eq!(bbox, [12.5, -3.5, 12.5, -3.5]);
    assert!(!mask.contains(12.5, -3.5));
}

#[test]
fn linestring_populates_lines_without_polygon_containment() {
    let (mask, bbox) = PolygonMask::from_geojson(&json!({
        "type": "LineString",
        "coordinates": [[0.0, 0.0], [4.0, 4.0]]
    }))
    .unwrap();
    assert!(!mask.is_empty());
    assert_eq!(mask.lines.len(), 1);
    assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
    assert!(!mask.contains(2.0, 2.0));
}

#[test]
fn from_geojson_in_crs_reprojects_web_mercator_to_wgs84() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let poly = json!({
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&poly, Some(&merc)).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((mask.raw_bbox[0] - x0).abs() < 1e-6);
    assert!((mask.raw_bbox[1] - y0).abs() < 1e-6);
    assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
    assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
    assert!((bbox[0] - 0.0).abs() < 1e-9);
    assert!((bbox[1] - 0.0).abs() < 1e-9);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
    assert!(mask.contains(5.0, 20.0));
    assert!(!mask.contains(12.0, 20.0));
}

#[test]
fn from_geojson_uses_embedded_crs_member() {
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let poly = json!({
        "type": "Polygon",
        "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
}

#[test]
fn from_geojson_in_crs_explicit_crs_overrides_embedded_crs() {
    let poly = json!({
        "type": "Polygon",
        "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
        "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    });
    let (mask, bbox) =
        PolygonMask::from_geojson_in_crs(&poly, Some(&cogzilla_proj::CrsModel::Geographic))
            .unwrap();
    assert!(!mask.coord_crs_projected);
    assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
}

#[test]
fn extract_geojson_crs_string_shorthand() {
    let crs = extract_geojson_crs(&json!({ "crs": "EPSG:3857" }))
        .unwrap()
        .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_feature_top_level_overrides_geometry_crs() {
    let crs = extract_geojson_crs(&json!({
        "type": "Feature",
        "crs": "EPSG:3857",
        "geometry": {
            "type": "Point",
            "coordinates": [0.0, 0.0],
            "crs": { "type": "EPSG", "properties": { "code": 4326 } }
        }
    }))
    .unwrap()
    .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_epsg_prefixed_string_code() {
    let crs = extract_geojson_crs(&json!({
        "crs": { "type": "EPSG", "properties": { "code": "EPSG:3857" } }
    }))
    .unwrap()
    .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_missing_name_property_returns_bad_request() {
    let err = extract_geojson_crs(&json!({
        "crs": { "type": "name", "properties": {} }
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("properties.name")));
}

#[test]
fn extract_geojson_crs_missing_epsg_code_returns_bad_request() {
    let err = extract_geojson_crs(&json!({
        "crs": { "type": "EPSG", "properties": {} }
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("properties.code")));
}

#[test]
fn bbox_in_crs_projects_wgs84_polygon_to_web_mercator() {
    let (mask, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 45.0], [0.0, 45.0], [0.0, 0.0]]]
    }))
    .unwrap();
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let proj_bbox = mask.bbox_in_crs(&merc).expect("non-degenerate projected bbox");
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    assert!((proj_bbox[0] - x0).abs() < 1e-4);
    assert!((proj_bbox[1] - y0).abs() < 1e-4);
    assert!((proj_bbox[2] - x1).abs() < 1e-4);
    assert!((proj_bbox[3] - y1).abs() < 1e-4);
}

#[test]
fn bbox_in_crs_returns_none_for_single_point() {
    let (mask, _) = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": [5.0, 10.0]
    }))
    .unwrap();
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    assert!(mask.bbox_in_crs(&merc).is_none());
}

#[test]
fn feature_missing_geometry_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Feature",
        "properties": {}
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing geometry")));
}

#[test]
fn feature_null_geometry_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Feature",
        "geometry": null
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("geometry.type")));
}

#[test]
fn feature_collection_missing_features_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "FeatureCollection"
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing features")));
}

#[test]
fn feature_collection_exceeding_max_features_returns_bad_request() {
    let features: Vec<serde_json::Value> = (0..65)
        .map(|i| {
            json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": [i as f64, 0.0] }
            })
        })
        .collect();
    let err = PolygonMask::from_geojson(&json!({
        "type": "FeatureCollection",
        "features": features
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("max 64")));
}

#[test]
fn geometry_collection_missing_geometries_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "GeometryCollection"
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing geometries")));
}

#[test]
fn geometry_collection_exceeding_max_leaves_returns_bad_request() {
    let geoms: Vec<serde_json::Value> = (0..=MAX_LEAF_GEOMETRIES)
        .map(|i| json!({ "type": "Point", "coordinates": [i as f64, 0.0] }))
        .collect();
    let err = PolygonMask::from_geojson(&json!({
        "type": "GeometryCollection",
        "geometries": geoms
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("max")));
}

#[test]
fn polygon_empty_rings_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": []
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("empty or degenerate")));
}

#[test]
fn linestring_fewer_than_two_vertices_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "LineString",
        "coordinates": [[1.0, 2.0]]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("at least 2")));
}

#[test]
fn non_numeric_coordinate_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": ["abc", 1.0]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("numeric")));
}

#[test]
fn short_coordinate_array_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Point",
        "coordinates": [1.0]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("[lon, lat]")));
}

#[test]
fn missing_geometry_type_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "coordinates": [0.0, 0.0]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("geometry.type")));
}

#[test]
fn missing_coordinates_returns_bad_request() {
    let err = PolygonMask::from_geojson(&json!({
        "type": "Point"
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("coordinates")));
}

#[test]
fn polygon_exceeding_max_rings_returns_bad_request() {
    let ring = json!([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
    let rings = vec![ring; MAX_POLYGON_RINGS + 1];
    let err = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": rings
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("rings/lines")));
}

#[test]
fn polygon_exceeding_max_vertices_returns_bad_request() {
    let ring: Vec<serde_json::Value> = (0..=MAX_POLYGON_VERTICES)
        .map(|i| {
            let angle = (i as f64) * 2.0 * std::f64::consts::PI / (MAX_POLYGON_VERTICES as f64);
            json!([angle.cos(), angle.sin()])
        })
        .collect();
    let err = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [ring]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("vertices")));
}

#[test]
fn check_work_budget_exact_boundary() {
    let (mask, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]
    }))
    .unwrap();
    assert_eq!(mask.vertex_count(), 4);
    assert!(mask.check_work_budget(64_000_000).is_ok());
    let err = mask.check_work_budget(64_000_001).unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("work budget")));
}

#[test]
fn check_work_budget_overflow_rejected() {
    let (mask, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]
    }))
    .unwrap();
    let err = mask.check_work_budget(usize::MAX).unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("work budget")));
}

#[test]
fn from_zone_geometry_non_finite_coord_returns_bad_request() {
    let err_nan =
        PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Point([f64::NAN, 0.0]), None)
            .unwrap_err();
    assert!(matches!(err_nan, ZonalError::BadRequest(ref m) if m.contains("finite")));

    let err_inf = PolygonMask::from_zone_geometry_in_crs(
        &ZoneGeometry::Point([0.0, f64::INFINITY]),
        None,
    )
    .unwrap_err();
    assert!(matches!(err_inf, ZonalError::BadRequest(ref m) if m.contains("finite")));
}

#[test]
fn from_zone_geometry_reprojects_projected_polygon() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let geom = ZoneGeometry::Polygon(vec![vec![
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
        [x0, y0],
    ]]);
    let (mask, bbox) = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&merc)).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
    assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
    assert!((bbox[0] - 0.0).abs() < 1e-9);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
    assert!(mask.contains(5.0, 20.0));
}

#[test]
fn from_zone_geometry_out_of_bounds_wgs84_returns_bad_request() {
    let err = PolygonMask::from_zone_geometry_in_crs(
        &ZoneGeometry::Point([500_000.0, 4_200_000.0]),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
}

#[test]
fn zone_geometry_to_geojson_reprojects_polygon_to_wgs84() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let geom = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [x1, 0.0],
        [x1, y1],
        [0.0, y1],
        [0.0, 0.0],
    ]]);
    let gj = zone_geometry_to_geojson(&geom, Some(&merc));
    assert_eq!(gj["type"], "Polygon");
    let corner = &gj["coordinates"][0][2];
    assert!((corner[0].as_f64().unwrap() - 10.0).abs() < 1e-9);
    assert!((corner[1].as_f64().unwrap() - 45.0).abs() < 1e-9);
}

#[test]
fn feature_collection_combined_frontier_exceeding_max_leaves_returns_bad_request() {
    let geoms: Vec<serde_json::Value> = (0..MAX_LEAF_GEOMETRIES)
        .map(|i| json!({ "type": "Point", "coordinates": [i as f64, 0.0] }))
        .collect();
    let err = PolygonMask::from_geojson(&json!({
        "type": "FeatureCollection",
        "features": [
            { "type": "Feature", "geometry": { "type": "GeometryCollection", "geometries": geoms } },
            { "type": "Feature", "geometry": { "type": "Point", "coordinates": [1.0, 1.0] } }
        ]
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("max 64")));
}

#[test]
fn zone_value_to_json_non_finite_floats_become_null() {
    assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::INFINITY)), json!(null));
    assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::NEG_INFINITY)), json!(null));
}
