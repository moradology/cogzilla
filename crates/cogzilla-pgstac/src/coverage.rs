//! GeoJSON & shared coverage helpers for `cogzilla-pgstac`.

pub(crate) use cogzilla_catalog::coverage::{Coverage, Polygon, Ring, polygons_from_wkb};
pub use cogzilla_catalog::coverage::SampleGrid;
use serde_json::Value;

/// The polygons of a GeoJSON `Polygon` or `MultiPolygon`. `None` for any other geometry:
/// pgSTAC does no coverage arithmetic for those either.
pub(crate) fn polygons_from_geojson(geometry: &Value) -> Option<Vec<Polygon>> {
    let ring = |v: &Value| -> Option<Ring> {
        v.as_array()?
            .iter()
            .map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?]))
            .collect()
    };
    let polygon = |v: &Value| -> Option<Polygon> { v.as_array()?.iter().map(ring).collect() };
    let coordinates = geometry.get("coordinates")?;
    match geometry.get("type")?.as_str()? {
        "Polygon" => Some(vec![polygon(coordinates)?]),
        "MultiPolygon" => coordinates.as_array()?.iter().map(polygon).collect(),
        _ => None,
    }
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
    }
}
