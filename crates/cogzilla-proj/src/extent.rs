//! Direct CRS-to-CRS extent transformation without implicit WGS84 round-tripping (#3306).

use cogzilla_raster::Bounds;

use crate::CrsModel;

/// Transform `bounds` directly from `src` to `dst` without passing through WGS84 when
/// `src == dst` or when both CRSs are projected (#3306, #3110).
///
/// - When `src == dst`, returns `Some(bounds)` identically (zero reprojection noise).
/// - Otherwise transforms directly via `src.transformer_to(dst).bounds(bounds)`.
pub fn transform_extent_direct(bounds: Bounds, src: &CrsModel, dst: &CrsModel) -> Option<Bounds> {
    if src == dst {
        return Some(bounds);
    }
    src.transformer_to(dst).bounds(bounds).ok().filter(|b| {
        b.min_x.is_finite()
            && b.min_y.is_finite()
            && b.max_x.is_finite()
            && b.max_y.is_finite()
            && b.min_x < b.max_x
            && b.min_y < b.max_y
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_extent_direct_short_circuits_identity_and_avoids_wgs84_inflation_3306() {
        let utm32 = CrsModel::from_epsg(32632).expect("UTM 32N");
        let utm33 = CrsModel::from_epsg(32633).expect("UTM 33N");
        let src = Bounds::from_array([500_000.0, 5_000_000.0, 510_000.0, 5_010_000.0]);

        // Identity short-circuit is bit-exact.
        assert_eq!(transform_extent_direct(src, &utm32, &utm32), Some(src));

        // Direct UTM 32N -> UTM 33N stays tight (does not inflate by kilometers via WGS84).
        let direct = transform_extent_direct(src, &utm32, &utm33).expect("direct transform");
        let dx = direct.max_x - direct.min_x;
        let dy = direct.max_y - direct.min_y;
        assert!(
            dx > 9_500.0 && dx < 12_000.0 && dy > 9_500.0 && dy < 12_000.0,
            "unexpected cross-UTM extent span: {dx} x {dy}"
        );
    }
}
