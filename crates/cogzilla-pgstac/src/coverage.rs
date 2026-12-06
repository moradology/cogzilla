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
mod tests;
