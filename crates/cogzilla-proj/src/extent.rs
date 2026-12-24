//! Direct CRS-to-CRS extent transformation without implicit WGS84 round-tripping (#3306).

use cogzilla_raster::Bounds;

use crate::rotated::{self, Pole};
use crate::{CrsModel, Projection};

const ORIGIN_SHIFT: f64 = cogzilla_raster::mercator::ORIGIN_SHIFT;

/// Transform `bounds` directly from `src` to `dst` without passing through WGS84 when
/// `src == dst` or when both CRSs are projected (#3306, #3110).
///
/// - When `src == dst`, returns `Some(bounds)` identically (zero reprojection noise).
/// - Otherwise transforms directly via `src.transformer_to(dst).bounds(bounds)`.
pub fn transform_extent_direct(bounds: Bounds, src: &CrsModel, dst: &CrsModel) -> Option<Bounds> {
    if src == dst {
        return Some(bounds);
    }
    if dst.is_wgs84_degrees()
        && let Some(wgs84) = crate::rotated_wgs84_bounds(
            src,
            [bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y],
        )
    {
        return Some(Bounds::from_array(wgs84)).filter(valid);
    }
    let out = if matches!(src.projection(), Projection::RotatedPole(_)) {
        rotated_extent(bounds, src, dst)?
    } else {
        src.transformer_to(dst).bounds(bounds).ok()?
    };
    Some(out).filter(valid)
}

fn valid(b: &Bounds) -> bool {
    b.min_x.is_finite()
        && b.min_y.is_finite()
        && b.max_x.is_finite()
        && b.max_y.is_finite()
        && b.min_x < b.max_x
        && b.min_y < b.max_y
}

/// `Transformer::bounds` from a rotated-pole grid, correcting how it finds poles (#3278): one
/// may lie a turn away, and one on the boundary must not widen the extent to every longitude.
fn rotated_extent(bounds: Bounds, src: &CrsModel, dst: &CrsModel) -> Option<Bounds> {
    let bbox = [
        bounds.min_x.min(bounds.max_x),
        bounds.min_y.min(bounds.max_y),
        bounds.min_x.max(bounds.max_x),
        bounds.min_y.max(bounds.max_y),
    ];
    let poles = rotated::poles(src, bbox);
    let touches =
        poles.contains(&Pole::Boundary) && !poles.iter().any(|p| matches!(p, Pole::Inside(_)));
    let [x0, y0, x1, y1] = if touches { rotated::inset(bbox) } else { bbox };
    let transformer = src.transformer_to(dst);
    let mut out = transformer.bounds(Bounds::new(x0, y0, x1, y1)).ok()?;
    for (pole, lat) in poles.into_iter().zip([90.0, -90.0]) {
        match pole {
            // Shifting by whole turns leaves the image unchanged, so take the union.
            Pole::Inside(shift) if shift != 0.0 => {
                let turned = Bounds::new(x0 + shift, y0, x1 + shift, y1);
                out = union(out, transformer.bounds(turned).ok()?);
            }
            Pole::Boundary if dst.is_web_mercator() => {
                if lat > 0.0 {
                    out.max_y = out.max_y.max(ORIGIN_SHIFT);
                } else {
                    out.min_y = out.min_y.min(-ORIGIN_SHIFT);
                }
            }
            // The edge samples can step over the pole: add the point of the box nearest it.
            Pole::Boundary => {
                let (px, py) = src.from_lonlat_deg_raw(0.0, lat);
                let px = x0 + (px - x0).rem_euclid(360.0);
                // Past the east edge, the nearer end is whichever is less of a turn away.
                let px = if px <= x1 {
                    px
                } else if px - x1 < x0 + 360.0 - px {
                    x1
                } else {
                    x0
                };
                if let Ok((x, y)) = transformer.point(px, py.clamp(y0, y1)) {
                    out = union(out, Bounds::new(x, y, x, y));
                }
            }
            _ => {}
        }
    }
    Some(out)
}

fn union(a: Bounds, b: Bounds) -> Bounds {
    Bounds::new(
        a.min_x.min(b.min_x),
        a.min_y.min(b.min_y),
        a.max_x.max(b.max_x),
        a.max_y.max(b.max_y),
    )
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

    #[test]
    fn rotated_extent_reaches_a_pole_a_turn_away_3278() {
        let rotated = CrsModel::new(crate::Projection::RotatedPole(crate::RotatedPole::new(
            45.0, 0.0, 0.0,
        )));
        for turn in [-360.0, 0.0, 360.0] {
            let src = Bounds::new(turn + 178.5, -45.485, turn + 180.5, -43.505);
            let out = transform_extent_direct(src, &rotated, &CrsModel::WGS84).expect("extent");
            assert_eq!(
                [out.min_x, out.min_y, out.max_x],
                [-180.0, -90.0, 180.0],
                "{turn}"
            );
        }
    }

    fn rotated(pole_lat: f64, pole_lon: f64, grid_lon: f64) -> CrsModel {
        CrsModel::new(crate::Projection::RotatedPole(crate::RotatedPole::new(
            pole_lat, pole_lon, grid_lon,
        )))
    }

    #[test]
    fn rotated_wedges_and_corner_touches_stay_narrow_3278() {
        let identity = rotated(90.0, -180.0, 0.0);
        for (y0, y1) in [(80.0, 90.0), (-90.0, -80.0)] {
            let src = Bounds::new(-5.0, y0, 5.0, y1);
            let out = transform_extent_direct(src, &identity, &CrsModel::WGS84).expect("extent");
            for (got, want) in out.to_array().into_iter().zip([-5.0, y0, 5.0, y1]) {
                assert!((got - want).abs() < 1e-6, "{out:?}");
            }
            let merc = transform_extent_direct(src, &identity, &CrsModel::WEB_MERCATOR)
                .expect("mercator extent");
            assert!(
                merc.max_x < 600_000.0 && merc.min_x > -600_000.0,
                "{merc:?}"
            );
        }
        let corner = Bounds::new(180.0, -45.0, 181.0, -44.0);
        let crs = rotated(45.0, 0.0, 0.0);
        let out = transform_extent_direct(corner, &crs, &CrsModel::WGS84).expect("extent");
        assert_eq!(out.min_y, -90.0);
        assert!(out.max_x - out.min_x < 180.0, "{out:?}");
        let merc = transform_extent_direct(corner, &crs, &CrsModel::WEB_MERCATOR).expect("extent");
        assert!(merc.min_y <= -ORIGIN_SHIFT, "{merc:?}");
        assert!(merc.max_x - merc.min_x < ORIGIN_SHIFT, "{merc:?}");
    }

    #[test]
    fn wide_rotated_boxes_reach_their_extrema_3278() {
        let crs = rotated(45.0, 0.0, 45.0);
        for x0 in [0.0, -180.0, 17.0, 1e6] {
            let src = Bounds::new(x0, -2.0, x0 + 360.0, 2.0);
            let out = transform_extent_direct(src, &crs, &CrsModel::WGS84).expect("extent");
            for (got, want) in out.to_array().into_iter().zip([-180.0, -47.0, 180.0, 47.0]) {
                assert!((got - want).abs() < 1e-6, "{x0}: {out:?}");
            }
        }
    }

    /// Every point of a box lies inside its bounds, also for poles just off its edges.
    #[test]
    fn rotated_bounds_contain_the_footprint_3278() {
        let crs = rotated(45.0, 0.0, 0.0);
        for x0 in [-200.0, 0.0, 177.0, 179.999, 180.0, 180.001, 300.0] {
            for y0 in [-50.0, -45.001, -45.0, -44.999, -2.0, 40.0] {
                for (w, h) in [(1.0, 1.0), (90.0, 3.0), (300.0, 10.0)] {
                    let bbox = [x0, y0, x0 + w, y0 + h];
                    let [west, south, east, north] =
                        crate::rotated_wgs84_bounds(&crs, bbox).expect("bounds");
                    for i in 0..=40 {
                        for j in 0..=40 {
                            let (x, y) = (x0 + w * i as f64 / 40.0, y0 + h * j as f64 / 40.0);
                            let (lon, lat) = crs.to_lonlat_deg_raw(x, y);
                            assert!(lat >= south - 0.02 && lat <= north + 0.02, "{bbox:?}");
                            let east_of_west = (lon - west + 0.05).rem_euclid(360.0);
                            assert!(
                                lat.abs() > 89.9 || east_of_west <= east - west + 0.1,
                                "{bbox:?} ({x}, {y}) -> {lon} {lat} not in {west}..{east}"
                            );
                        }
                    }
                }
            }
        }
    }
}
