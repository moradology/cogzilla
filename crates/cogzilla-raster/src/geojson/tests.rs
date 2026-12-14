use serde_json::json;

use super::*;

#[derive(Default)]
struct Recorder {
    events: Vec<String>,
}

impl GeoJsonVisitor for Recorder {
    type Error = GeoJsonError;

    fn on_null(&mut self) -> Result<(), GeoJsonError> {
        self.events.push("null".into());
        Ok(())
    }
    fn begin_geometry(&mut self, kind: GeoJsonKind, count: usize) -> Result<(), GeoJsonError> {
        self.events.push(format!("begin:{kind:?}({count})"));
        Ok(())
    }
    fn begin_ring(&mut self, len: usize) -> Result<(), GeoJsonError> {
        self.events.push(format!("ring({len})"));
        Ok(())
    }
    fn on_xy(&mut self, [x, y]: [f64; 2]) -> Result<(), GeoJsonError> {
        self.events.push(format!("xy({x},{y})"));
        Ok(())
    }
    fn end_geometry(&mut self, kind: GeoJsonKind) -> Result<(), GeoJsonError> {
        self.events.push(format!("end:{kind:?}"));
        Ok(())
    }
}

#[test]
fn strict_and_lenient_modes_differ_on_bad_coords_and_unknown_types() {
    let limits = GeoJsonLimits {
        max_node_depth: 8,
        max_collection_levels: None,
        max_leaves: None,
    };
    let ls = json!({
        "type": "LineString",
        "coordinates": [[1.0, 2.0, 99.0], ["bad", 3.0], [4.0], [5.0, 6.0]]
    });
    let mut strict = Recorder::default();
    assert!(walk_geojson_geometry(&ls, GeoJsonMode::Strict, limits, &mut strict).is_err());

    let mut lenient = Recorder::default();
    walk_geojson_geometry(&ls, GeoJsonMode::Lenient, limits, &mut lenient).unwrap();
    assert_eq!(
        lenient.events,
        vec![
            "begin:LineString(4)",
            "xy(1,2)",
            "xy(5,6)",
            "end:LineString"
        ]
    );

    let unknown = json!({"type": "Circle", "coordinates": [0.0, 0.0]});
    let err =
        walk_geojson_geometry(&unknown, GeoJsonMode::Strict, limits, &mut strict).unwrap_err();
    assert!(
        err.to_string()
            .contains("unsupported GeoJSON geometry type")
    );

    let mut lenient_u = Recorder::default();
    walk_geojson_geometry(&unknown, GeoJsonMode::Lenient, limits, &mut lenient_u).unwrap();
    assert_eq!(lenient_u.events, vec!["null"]);
}

#[test]
fn depth_collection_level_and_leaf_limits() {
    let mut nested = json!({"type": "Point", "coordinates": [1.0, 2.0]});
    for _ in 0..3 {
        nested = json!({"type": "GeometryCollection", "geometries": [nested]});
    }
    // Depth 3 leaf succeeds with max_node_depth=3 and max_collection_levels=Some(3)
    let mut rec = Recorder::default();
    walk_geojson_geometry(
        &nested,
        GeoJsonMode::Strict,
        GeoJsonLimits {
            max_node_depth: 3,
            max_collection_levels: Some(3),
            max_leaves: Some(4),
        },
        &mut rec,
    )
    .unwrap();
    assert!(rec.events.iter().any(|e| e == "xy(1,2)"));

    // Empty GeometryCollection at depth 3 fails when max_collection_levels=Some(3)
    let mut empty_at_3 = json!({"type": "GeometryCollection", "geometries": []});
    for _ in 0..3 {
        empty_at_3 = json!({"type": "GeometryCollection", "geometries": [empty_at_3]});
    }
    let err = walk_geojson_geometry(
        &empty_at_3,
        GeoJsonMode::Strict,
        GeoJsonLimits {
            max_node_depth: 3,
            max_collection_levels: Some(3),
            max_leaves: None,
        },
        &mut Recorder::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("nesting depth"));

    // Combined frontier across multiple roots enforces max_leaves
    let gc = json!({
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Point", "coordinates": [0.0, 0.0]},
            {"type": "Point", "coordinates": [1.0, 1.0]}
        ]
    });
    let pt = json!({"type": "Point", "coordinates": [2.0, 2.0]});
    let roots = [&gc, &pt];
    let err = walk_geojson(
        roots.into_iter(),
        GeoJsonMode::Strict,
        GeoJsonLimits {
            max_node_depth: 8,
            max_collection_levels: Some(8),
            max_leaves: Some(2),
        },
        &mut Recorder::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("max 2 geometries"));
}
