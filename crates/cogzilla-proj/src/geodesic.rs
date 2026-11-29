//! Pure-Rust WGS84 ellipsoidal geodesic inverse and direct solvers (#732).
//!
//! Uses Vincenty's iterative formulae on the WGS84 reference ellipsoid with a smooth
//! spherical great-circle fallback for near-antipodal pairs, plus longitude unwrapping
//! across the ±180° antimeridian so shortest-arc segments never wrap the long way round.

use crate::normalize_geographic_lon;

/// WGS84 semi-major axis in metres.
pub const WGS84_A: f64 = 6_378_137.0;
/// WGS84 flattening.
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
/// WGS84 semi-minor axis in metres.
pub const WGS84_B: f64 = WGS84_A * (1.0 - WGS84_F);
/// WGS84 first eccentricity squared (`2f - f^2`).
pub const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
/// Mean ellipsoidal radius `(2a + b) / 3` used strictly for near-antipodal fallback.
const WGS84_MEAN_R: f64 = (2.0 * WGS84_A + WGS84_B) / 3.0;

/// Result of solving the WGS84 inverse geodesic problem between two points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeodesicInverse {
    /// Geodesic arc length along the WGS84 ellipsoid in metres (`>= 0`).
    pub distance_m: f64,
    /// Initial forward azimuth at point 1 in degrees clockwise from north (`[-180, 180]`).
    pub azi1_deg: f64,
    /// Forward azimuth arriving at point 2 in degrees clockwise from north (`[-180, 180]`).
    pub azi2_deg: f64,
}

/// Result of solving the WGS84 direct geodesic problem from a start point, azimuth, and distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeodesicDirect {
    /// Destination longitude normalized into `[-180°, +180°]`.
    pub lon_deg: f64,
    /// Destination latitude in degrees (`[-90°, +90°]`).
    pub lat_deg: f64,
    /// Forward azimuth arriving at destination in degrees clockwise from north (`[-180, 180]`).
    pub azi2_deg: f64,
}

/// Unwrap `lon_deg` by whole multiples of 360° so it lies within `[-180°, +180°]` of `ref_lon_deg`.
#[inline]
pub fn unwrap_lon_near(lon_deg: f64, ref_lon_deg: f64) -> f64 {
    let diff = (lon_deg - ref_lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    ref_lon_deg + diff
}

/// Solve the WGS84 inverse geodesic problem from `(lon1_deg, lat1_deg)` to `(lon2_deg, lat2_deg)`.
pub fn geodesic_inverse(
    lon1_deg: f64,
    lat1_deg: f64,
    lon2_deg: f64,
    lat2_deg: f64,
) -> GeodesicInverse {
    let lat1 = lat1_deg.clamp(-90.0, 90.0).to_radians();
    let lat2 = lat2_deg.clamp(-90.0, 90.0).to_radians();
    // Shortest longitudinal difference in (-pi, pi].
    let dlon_deg = (lon2_deg - lon1_deg + 180.0).rem_euclid(360.0) - 180.0;
    if dlon_deg.abs() <= 1e-13 && (lat2 - lat1).abs() <= 1e-13 {
        return GeodesicInverse {
            distance_m: 0.0,
            azi1_deg: 0.0,
            azi2_deg: 0.0,
        };
    }

    let l = dlon_deg.to_radians();
    let u1 = ((1.0 - WGS84_F) * lat1.tan()).atan();
    let u2 = ((1.0 - WGS84_F) * lat2.tan()).atan();
    let (sin_u1, cos_u1) = u1.sin_cos();
    let (sin_u2, cos_u2) = u2.sin_cos();

    let mut lambda = l;
    let mut sin_sigma = 0.0;
    let mut cos_sigma = 0.0;
    let mut sigma = 0.0;
    let mut cos_sq_alpha = 0.0;
    let mut cos_2sigma_m = 0.0;

    let mut converged = false;
    for _ in 0..200 {
        let (sin_l, cos_l) = lambda.sin_cos();
        let t1 = cos_u2 * sin_l;
        let t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_l;
        sin_sigma = (t1 * t1 + t2 * t2).sqrt();
        if sin_sigma == 0.0 {
            return GeodesicInverse {
                distance_m: 0.0,
                azi1_deg: 0.0,
                azi2_deg: 0.0,
            };
        }
        cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_l;
        sigma = sin_sigma.atan2(cos_sigma);
        let sin_alpha = cos_u1 * cos_u2 * sin_l / sin_sigma;
        cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;
        cos_2sigma_m = if cos_sq_alpha.abs() < 1e-15 {
            0.0
        } else {
            cos_sigma - 2.0 * sin_u1 * sin_u2 / cos_sq_alpha
        };
        let c = (WGS84_F / 16.0) * cos_sq_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos_sq_alpha));
        let lambda_prev = lambda;
        lambda = l
            + (1.0 - c)
                * WGS84_F
                * sin_alpha
                * (sigma
                    + c * sin_sigma
                        * (cos_2sigma_m + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));
        if (lambda - lambda_prev).abs() <= 1e-12 {
            converged = true;
            break;
        }
        if lambda.abs() > std::f64::consts::PI {
            break;
        }
    }

    if !converged {
        return spherical_inverse_fallback(lat1, lat2, l);
    }

    let u_sq = cos_sq_alpha * (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B);
    let big_a = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
    let big_b = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
    let delta_sigma = big_b
        * sin_sigma
        * (cos_2sigma_m
            + (big_b / 4.0)
                * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                    - (big_b / 6.0)
                        * cos_2sigma_m
                        * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                        * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));

    let s = WGS84_B * big_a * (sigma - delta_sigma);
    let (sin_l, cos_l) = lambda.sin_cos();
    let azi1 = (cos_u2 * sin_l).atan2(cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_l);
    let azi2 = (cos_u1 * sin_l).atan2(-sin_u1 * cos_u2 + cos_u1 * sin_u2 * cos_l);

    GeodesicInverse {
        distance_m: if s.is_finite() { s.max(0.0) } else { 0.0 },
        azi1_deg: azi1.to_degrees(),
        azi2_deg: azi2.to_degrees(),
    }
}

/// Spherical great-circle inverse fallback when Vincenty diverges (near-antipodal endpoints).
fn spherical_inverse_fallback(lat1: f64, lat2: f64, dlon: f64) -> GeodesicInverse {
    let (sin1, cos1) = lat1.sin_cos();
    let (sin2, cos2) = lat2.sin_cos();
    let (sin_dl, cos_dl) = dlon.sin_cos();
    let h = ((lat2 - lat1) * 0.5).sin().powi(2) + cos1 * cos2 * (dlon * 0.5).sin().powi(2);
    let sigma = 2.0 * h.clamp(0.0, 1.0).sqrt().asin();
    let azi1 = (sin_dl * cos2).atan2(cos1 * sin2 - sin1 * cos2 * cos_dl);
    let azi2 = (sin_dl * cos1).atan2(-sin1 * cos2 + cos1 * sin2 * cos_dl);
    GeodesicInverse {
        distance_m: WGS84_MEAN_R * sigma,
        azi1_deg: azi1.to_degrees(),
        azi2_deg: azi2.to_degrees(),
    }
}

/// Solve the WGS84 direct geodesic problem from `(lon1_deg, lat1_deg)`, forward azimuth `azi1_deg`,
/// and arc length `distance_m` along the ellipsoid.
pub fn geodesic_direct(
    lon1_deg: f64,
    lat1_deg: f64,
    azi1_deg: f64,
    distance_m: f64,
) -> GeodesicDirect {
    if !distance_m.is_finite() || distance_m.abs() <= 1e-12 {
        let lon = normalize_geographic_lon(lon1_deg).unwrap_or(lon1_deg);
        return GeodesicDirect {
            lon_deg: lon,
            lat_deg: lat1_deg.clamp(-90.0, 90.0),
            azi2_deg: azi1_deg,
        };
    }

    let lat1 = lat1_deg.clamp(-90.0, 90.0).to_radians();
    let alpha1 = azi1_deg.to_radians();
    let (sin_alpha1, cos_alpha1) = alpha1.sin_cos();

    let tan_u1 = (1.0 - WGS84_F) * lat1.tan();
    let cos_u1 = 1.0 / (1.0 + tan_u1 * tan_u1).sqrt();
    let sin_u1 = tan_u1 * cos_u1;

    let sigma1 = tan_u1.atan2(cos_alpha1);
    let sin_alpha = cos_u1 * sin_alpha1;
    let cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;
    let u_sq = cos_sq_alpha * (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B);
    let big_a = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
    let big_b = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));

    let mut sigma = distance_m / (WGS84_B * big_a);
    let mut cos_2sigma_m = 0.0;
    let mut sin_sigma = 0.0;
    let mut cos_sigma = 1.0;
    for _ in 0..200 {
        cos_2sigma_m = (2.0 * sigma1 + sigma).cos();
        (sin_sigma, cos_sigma) = sigma.sin_cos();
        let delta_sigma = big_b
            * sin_sigma
            * (cos_2sigma_m
                + (big_b / 4.0)
                    * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                        - (big_b / 6.0)
                            * cos_2sigma_m
                            * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                            * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));
        let sigma_prev = sigma;
        sigma = distance_m / (WGS84_B * big_a) + delta_sigma;
        if (sigma - sigma_prev).abs() <= 1e-12 {
            break;
        }
    }

    let tmp = sin_u1 * sin_sigma - cos_u1 * cos_sigma * cos_alpha1;
    let lat2 = (sin_u1 * cos_sigma + cos_u1 * sin_sigma * cos_alpha1)
        .atan2((1.0 - WGS84_F) * (sin_alpha * sin_alpha + tmp * tmp).sqrt());
    let lambda = (sin_sigma * sin_alpha1).atan2(cos_u1 * cos_sigma - sin_u1 * sin_sigma * cos_alpha1);
    let c = (WGS84_F / 16.0) * cos_sq_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos_sq_alpha));
    let l = lambda
        - (1.0 - c)
            * WGS84_F
            * sin_alpha
            * (sigma
                + c * sin_sigma
                    * (cos_2sigma_m + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));

    let raw_lon2 = lon1_deg + l.to_degrees();
    let lon_deg = normalize_geographic_lon(raw_lon2).unwrap_or(raw_lon2);
    let azi2 = sin_alpha.atan2(-tmp);

    GeodesicDirect {
        lon_deg,
        lat_deg: lat2.to_degrees().clamp(-90.0, 90.0),
        azi2_deg: azi2.to_degrees(),
    }
}

/// Compute a safe WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounding box enclosing a geodesic
/// disk of `radius_m` metres around `(lon_deg, lat_deg)`.
///
/// Samples `64` perimeter bearings via [`geodesic_direct`], unwraps longitudes near `lon_deg`
/// across the ±180° antimeridian, and checks North/South pole containment via
/// [`geodesic_inverse`] so polar circles span `[-180, 180]` and clamp to `±90°`.
/// When crossing the antimeridian without enclosing a pole, returns `min_lon > max_lon`
/// (`[west, south, east, north]`), matching `cogzilla`'s antimeridian bbox convention.
pub fn geodesic_circle_wgs84_bbox(lon_deg: f64, lat_deg: f64, radius_m: f64) -> [f64; 4] {
    let obs_lon = normalize_geographic_lon(lon_deg).unwrap_or(lon_deg.clamp(-180.0, 180.0));
    let obs_lat = lat_deg.clamp(-90.0, 90.0);
    let r = radius_m.max(0.0);
    if r == 0.0 {
        return [obs_lon, obs_lat, obs_lon, obs_lat];
    }

    const SAMPLES: usize = 64;
    let mut min_lon = obs_lon;
    let mut max_lon = obs_lon;
    let mut min_lat = obs_lat;
    let mut max_lat = obs_lat;

    for i in 0..SAMPLES {
        let az = (i as f64) * (360.0 / (SAMPLES as f64));
        let pt = geodesic_direct(obs_lon, obs_lat, az, r);
        let u_lon = unwrap_lon_near(pt.lon_deg, obs_lon);
        min_lon = min_lon.min(u_lon);
        max_lon = max_lon.max(u_lon);
        min_lat = min_lat.min(pt.lat_deg);
        max_lat = max_lat.max(pt.lat_deg);
    }

    let north_pole_contained = geodesic_inverse(obs_lon, obs_lat, obs_lon, 90.0).distance_m <= r + 1.0;
    let south_pole_contained = geodesic_inverse(obs_lon, obs_lat, obs_lon, -90.0).distance_m <= r + 1.0;

    if north_pole_contained {
        max_lat = 90.0;
    }
    if south_pole_contained {
        min_lat = -90.0;
    }
    if north_pole_contained || south_pole_contained || (max_lon - min_lon) >= 360.0 - 1e-6 {
        return [-180.0, min_lat.clamp(-90.0, 90.0), 180.0, max_lat.clamp(-90.0, 90.0)];
    }

    let w = normalize_geographic_lon(min_lon).unwrap_or(min_lon.clamp(-180.0, 180.0));
    let e = normalize_geographic_lon(max_lon).unwrap_or(max_lon.clamp(-180.0, 180.0));
    [w, min_lat.clamp(-90.0, 90.0), e, max_lat.clamp(-90.0, 90.0)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_and_cardinal_distances_match_wgs84() {
        let z = geodesic_inverse(-122.0, 47.0, -122.0, 47.0);
        assert_eq!(z.distance_m, 0.0);

        // 1 degree along equator on WGS84 = pi/180 * a = 111_319.49079 m
        let eq = geodesic_inverse(0.0, 0.0, 1.0, 0.0);
        assert!((eq.distance_m - 111_319.49).abs() < 0.05, "eq={}", eq.distance_m);

        // 1 degree along meridian 44.5 -> 45.5 N = ~111_131.75 m
        let mer = geodesic_inverse(0.0, 44.5, 0.0, 45.5);
        assert!((mer.distance_m - 111_131.75).abs() < 0.5, "mer={}", mer.distance_m);
    }

    #[test]
    fn inverse_direct_roundtrip_and_great_circle_bow_over_2700km() {
        // Seattle -> Chicago (~2,790 km): geodesic midpoint bows meaningfully north of linear lat!
        let (lon1, lat1) = (-122.3321, 47.6062);
        let (lon2, lat2) = (-87.6298, 41.8781);
        let inv = geodesic_inverse(lon1, lat1, lon2, lat2);
        assert!(inv.distance_m > 2_700_000.0 && inv.distance_m < 2_900_000.0);

        let end = geodesic_direct(lon1, lat1, inv.azi1_deg, inv.distance_m);
        assert!((end.lon_deg - lon2).abs() < 1e-7);
        assert!((end.lat_deg - lat2).abs() < 1e-7);

        let mid = geodesic_direct(lon1, lat1, inv.azi1_deg, inv.distance_m * 0.5);
        let linear_mid_lat = 0.5 * (lat1 + lat2);
        assert!(
            mid.lat_deg > linear_mid_lat + 1.2,
            "expected geodesic midpoint ({}) to bow well north of linear midpoint ({linear_mid_lat})",
            mid.lat_deg
        );
    }

    #[test]
    fn antimeridian_crossing_takes_short_2deg_arc_and_antipodes_converge() {
        let cross = geodesic_inverse(179.0, 20.0, -179.0, 20.0);
        // 2 degrees at 20N is ~209 km, NOT 358 degrees (~37,000 km)
        assert!(cross.distance_m > 200_000.0 && cross.distance_m < 220_000.0, "dist={}", cross.distance_m);
        let mid = geodesic_direct(179.0, 20.0, cross.azi1_deg, cross.distance_m * 0.5);
        assert!(mid.lon_deg.abs() > 179.5, "mid lon should cross 180, got {}", mid.lon_deg);

        // Near-antipodal pair finishes cleanly with finite distance near half-Earth circumference
        let anti = geodesic_inverse(-120.0, 35.0, 59.999, -35.0);
        assert!(anti.distance_m.is_finite() && anti.distance_m > 19_900_000.0);
    }

    #[test]
    fn circle_bbox_handles_antimeridian_and_pole_containment() {
        // Antimeridian crossing: 179.8°E + 50 km -> west > east ([west, south, east, north])
        let anti = geodesic_circle_wgs84_bbox(179.8, 20.0, 50_000.0);
        assert!(anti[0] > 179.0 && anti[2] < -179.0, "anti={anti:?}");
        assert!(anti[1] < 20.0 && anti[3] > 20.0);

        // North pole containment: 89.7°N + 60 km -> spans [-180, 180] and reaches 90.0
        let pole = geodesic_circle_wgs84_bbox(15.0, 89.7, 60_000.0);
        assert_eq!(pole[0], -180.0);
        assert_eq!(pole[2], 180.0);
        assert_eq!(pole[3], 90.0);
    }
}
