//! Request sample grids, ISO/EWKB polygon extraction, and bitset coverage tracking.
//!
//! Used by `cogzilla-catalog`'s STAC-GeoParquet backend and downstream mosaic scanners
//! to stop scanning scenes as soon as every sample in the target window or bbox is covered.

mod sample_grid;
/// A single ring of `[x, y]` vertices.
pub type Ring = Vec<[f64; 2]>;
/// A polygon represented as `[exterior, hole1, ...]`.
pub type Polygon = Vec<Ring>;
pub use sample_grid::{SampleCoverage as Coverage, SampleGrid};

/// Result of decoding an ISO WKB / EWKB geometry's envelope and polygons in one checked pass.
#[cfg(feature = "parquet")]
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWkb {
    /// 2D `[xmin, ymin, xmax, ymax]` envelope, or `None` for a valid empty geometry.
    pub envelope: Option<[f64; 4]>,
    /// Extracted polygons (empty for non-polygonal geometries).
    pub polygons: Vec<Polygon>,
}

#[cfg(feature = "parquet")]
pub use parqour::wkb::WkbDecodeError;

#[cfg(feature = "parquet")]
use parqour::wkb::{WkbCoordIter, WkbVisitor, walk_wkb};

#[cfg(feature = "parquet")]
#[inline]
fn extend_envelope(env: &mut Option<[f64; 4]>, [x, y]: [f64; 2]) -> Result<(), WkbDecodeError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(WkbDecodeError::NonFinite(
            "non-finite coordinate in WKB geometry".into(),
        ));
    }
    *env = Some(match *env {
        Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
        None => [x, y, x, y],
    });
    Ok(())
}

#[cfg(feature = "parquet")]
struct CatalogWkbVisitor<'a> {
    env: Option<[f64; 4]>,
    polygons: Option<&'a mut Vec<Polygon>>,
    current_polygon: Option<Polygon>,
    spherical_edges: bool,
}

#[cfg(feature = "parquet")]
impl WkbVisitor for CatalogWkbVisitor<'_> {
    #[inline]
    fn on_point(&mut self, xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        if !(xy[0].is_nan() && xy[1].is_nan()) {
            extend_envelope(&mut self.env, xy)?;
        }
        Ok(())
    }

    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        // The vertex envelope need not enclose a great-circle arc.
        if self.spherical_edges && coords.len() > 1 {
            self.env = Some([-180.0, -90.0, 180.0, 90.0]);
        }
        for xy in coords {
            extend_envelope(&mut self.env, xy)?;
        }
        Ok(())
    }

    fn begin_polygon(&mut self, num_rings: usize) -> Result<(), WkbDecodeError> {
        if self.polygons.is_some() {
            self.current_polygon = Some(Polygon::with_capacity(num_rings));
        }
        Ok(())
    }

    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        if self.spherical_edges {
            return self.on_linestring(coords);
        }
        let mut ring = self
            .current_polygon
            .as_ref()
            .map(|_| Ring::with_capacity(coords.len()));
        for xy in coords {
            extend_envelope(&mut self.env, xy)?;
            if let Some(r) = ring.as_mut() {
                r.push(xy);
            }
        }
        if let (Some(poly), Some(r)) = (self.current_polygon.as_mut(), ring) {
            poly.push(r);
        }
        Ok(())
    }

    fn end_polygon(&mut self) -> Result<(), WkbDecodeError> {
        if let (Some(out), Some(poly)) = (self.polygons.as_mut(), self.current_polygon.take()) {
            out.push(poly);
        }
        Ok(())
    }
}

#[cfg(feature = "parquet")]
pub(crate) fn walk_catalog_wkb(
    wkb: &[u8],
    polygons: Option<&mut Vec<Polygon>>,
    spherical_edges: bool,
) -> Result<Option<[f64; 4]>, WkbDecodeError> {
    let mut visitor = CatalogWkbVisitor {
        env: None,
        polygons,
        current_polygon: None,
        spherical_edges,
    };
    let consumed = walk_wkb(
        wkb,
        parqour::wkb::WkbValidation::AllowTrailingBytes,
        &mut visitor,
    )?;
    if consumed != wkb.len() {
        return Err(WkbDecodeError::Malformed(format!(
            "trailing garbage in WKB geometry payload ({} unexpected byte(s))",
            wkb.len() - consumed
        )));
    }
    Ok(visitor.env)
}

/// Decode both the 2D `[xmin, ymin, xmax, ymax]` envelope and any polygons of an ISO WKB / EWKB
/// geometry in a single checked pass, returning a structured [`WkbDecodeError`].
#[cfg(feature = "parquet")]
pub fn decode_wkb_structured(wkb: &[u8]) -> Result<DecodedWkb, WkbDecodeError> {
    decode_wkb_with_edges(wkb, false)
}

#[cfg(feature = "parquet")]
pub(crate) fn decode_wkb_with_edges(
    wkb: &[u8],
    spherical: bool,
) -> Result<DecodedWkb, WkbDecodeError> {
    let mut polygons = Vec::new();
    let envelope = walk_catalog_wkb(wkb, (!spherical).then_some(&mut polygons), spherical)?;
    Ok(DecodedWkb { envelope, polygons })
}

/// Decode both the 2D `[xmin, ymin, xmax, ymax]` envelope and any polygons of an ISO WKB / EWKB
/// geometry in a single checked pass.
///
/// Rejects empty buffers, truncated payloads, non-finite coordinates, unsupported geometry types,
/// mismatched collection children, excessive nesting depth, and trailing bytes after the geometry.
#[cfg(feature = "parquet")]
pub fn decode_wkb_checked(wkb: &[u8]) -> Result<DecodedWkb, String> {
    decode_wkb_structured(wkb).map_err(|e| e.to_string())
}

/// The polygons of a WKB geometry (ISO or EWKB). Points and lines have none. `None` for
/// bytes this does not read: a curve, a surface, a truncated value, or trailing garbage.
#[cfg(feature = "parquet")]
pub fn polygons_from_wkb(wkb: &[u8]) -> Option<Vec<Polygon>> {
    decode_wkb_structured(wkb).ok().map(|d| d.polygons)
}

/// Decode the 2D `[xmin, ymin, xmax, ymax]` envelope of any ISO WKB / EWKB geometry:
/// `Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, `MultiPolygon`, and
/// `GeometryCollection` (including ISO Z/M/ZM and EWKB Z/M/SRID flags).
///
/// Returns:
/// - `Ok(Some([xmin, ymin, xmax, ymax]))` for a valid non-empty geometry with finite coordinates.
/// - `Ok(None)` for a valid empty geometry (e.g., `POINT EMPTY`, `LINESTRING EMPTY`, empty collection).
/// - `Err(reason)` for malformed, truncated, unsupported, or trailing-garbage WKB payloads.
#[cfg(feature = "parquet")]
pub fn wkb_envelope(wkb: &[u8]) -> Result<Option<[f64; 4]>, String> {
    parqour::wkb::wkb_summary(wkb)
        .map(|s| s.bounds.map(|b| [b.xmin, b.ymin, b.xmax, b.ymax]))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
