//! GeoJSON & shared coverage helpers for `cogzilla-pgstac`.

pub(crate) use cogzilla_catalog::coverage::{Coverage, Polygon, polygons_from_wkb};
pub use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_raster::geojson::{
    GeoJsonError, GeoJsonKind, GeoJsonLimits, GeoJsonMode, GeoJsonVisitor, walk_geojson_geometry,
};
use serde_json::Value;

/// The polygons of a GeoJSON `Polygon` or `MultiPolygon`. `None` for any other geometry:
/// pgSTAC does no coverage arithmetic for those either.
pub(crate) fn polygons_from_geojson(geometry: &Value) -> Option<Vec<Polygon>> {
    if !matches!(
        geometry.get("type").and_then(Value::as_str),
        Some("Polygon" | "MultiPolygon")
    ) {
        return None;
    }
    struct PolyVisitor(Vec<Polygon>);
    impl GeoJsonVisitor for PolyVisitor {
        type Error = GeoJsonError;

        fn begin_geometry(&mut self, kind: GeoJsonKind, _count: usize) -> Result<(), GeoJsonError> {
            if kind == GeoJsonKind::Polygon {
                self.0.push(Vec::new());
            }
            Ok(())
        }

        fn begin_ring(&mut self, _len: usize) -> Result<(), GeoJsonError> {
            if let Some(poly) = self.0.last_mut() {
                poly.push(Vec::new());
            }
            Ok(())
        }

        fn on_xy(&mut self, xy: [f64; 2]) -> Result<(), GeoJsonError> {
            if let Some(ring) = self.0.last_mut().and_then(|p| p.last_mut()) {
                ring.push(xy);
            }
            Ok(())
        }
    }
    let mut visitor = PolyVisitor(Vec::new());
    let limits = GeoJsonLimits {
        max_node_depth: 0,
        max_collection_levels: Some(0),
        max_leaves: None,
    };
    walk_geojson_geometry(geometry, GeoJsonMode::Strict, limits, &mut visitor).ok()?;
    Some(visitor.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn geojson_polygons() {
        let polygon = json!({"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]});
        assert_eq!(polygons_from_geojson(&polygon).map(|p| p.len()), Some(1));
        let multi = json!({"type": "MultiPolygon", "coordinates": [[[[0, 0], [0, 1], [1, 1], [0, 0]]], [[[5, 5], [5, 6], [6, 6], [5, 5]]]]});
        assert_eq!(polygons_from_geojson(&multi).map(|p| p.len()), Some(2));
        assert_eq!(polygons_from_geojson(&json!({"type": "Point", "coordinates": [1, 2]})), None);
        assert_eq!(polygons_from_geojson(&json!({"type": "Polygon", "coordinates": [[["a", 0]]]})), None);
    }

    #[test]
    fn geojson_polygons_handles_holes_3d_coords_and_malformed_inputs() {
        // Polygon with outer ring + hole and 3D [x, y, z] coordinates keeps [x, y].
        let with_hole = json!({
            "type": "Polygon",
            "coordinates": [
                [[0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10], [0, 0, 10]],
                [[2, 2, 5], [4, 2, 5], [4, 4, 5], [2, 4, 5], [2, 2, 5]]
            ]
        });
        let polys = polygons_from_geojson(&with_hole).unwrap();
        assert_eq!(polys.len(), 1);
        assert_eq!(polys[0].len(), 2);
        assert_eq!(polys[0][0][0], [0.0, 0.0]);
        assert_eq!(polys[0][1][1], [4.0, 2.0]);

        // Truncated coordinates, missing fields, and non-polygon geometry types return None.
        assert_eq!(polygons_from_geojson(&json!({"type": "Polygon", "coordinates": [[[1]]]})), None);
        assert_eq!(polygons_from_geojson(&json!({"type": "Polygon"})), None);
        assert_eq!(polygons_from_geojson(&json!({"coordinates": []})), None);
        assert_eq!(
            polygons_from_geojson(&json!({"type": "LineString", "coordinates": [[0, 0], [1, 1]]})),
            None
        );
        assert_eq!(
            polygons_from_geojson(&json!({"type": "Polygon", "coordinates": []})),
            Some(vec![vec![]])
        );
        assert_eq!(
            polygons_from_geojson(&json!({"type": "MultiPolygon", "coordinates": []})),
            Some(vec![])
        );
        assert_eq!(
            polygons_from_geojson(&json!({
                "type": "GeometryCollection",
                "geometries": [{"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}]
            })),
            None
        );
    }
}
