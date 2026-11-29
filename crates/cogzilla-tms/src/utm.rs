use cogzilla_proj::normalize_geographic_lon;

use crate::TmsError;

/// Select the standard WGS84 UTM or UPS EPSG code for a geographic `(lon, lat)` in degrees.
///
/// Implements the MGRS / NATO standard:
/// - Rejects non-finite coordinates, `|lat| > 90°`, or `|lon| > 720°`.
/// - Wraps longitudes within `[-720°, 720°]` into `[-180°, 180°]` via [`normalize_geographic_lon`].
/// - Polar UPS fallbacks: `lat > 84°` -> `EPSG:32661` (UPS North), `lat < -80°` -> `EPSG:32761` (UPS South).
/// - Southern Norway (`56° <= lat < 64°`, `3° <= lon < 12°`) -> `EPSG:32632` (zone 32N).
/// - Svalbard (`72° <= lat <= 84°`): `[0°, 9°) -> 32631`, `[9°, 21°) -> 32633`,
///   `[21°, 33°) -> 32635`, `[33°, 42°) -> 32637`.
/// - Standard WGS84 UTM zones `1..=60` (`lon = +180°` clamped to zone `60`):
///   `32600 + zone` for `lat >= 0°` and `32700 + zone` for `lat < 0°`.
pub fn auto_utm_epsg(lon: f64, lat: f64) -> Result<u16, TmsError> {
    if !lat.is_finite() || lat.abs() > 90.0 {
        return Err(TmsError::InvalidCoord { lon, lat });
    }
    let Some(lon_norm) = normalize_geographic_lon(lon) else {
        return Err(TmsError::InvalidCoord { lon, lat });
    };

    if lat > 84.0 {
        return Ok(32661);
    }
    if lat < -80.0 {
        return Ok(32761);
    }

    // Southern Norway exception: zone 32V extends west to 3°E.
    if (56.0..64.0).contains(&lat) && (3.0..12.0).contains(&lon_norm) {
        return Ok(32632);
    }

    // Svalbard exceptions (band X): zones 31X, 33X, 35X, 37X widened; 32X/34X/36X omitted.
    if (72.0..=84.0).contains(&lat) {
        if (0.0..9.0).contains(&lon_norm) {
            return Ok(32631);
        }
        if (9.0..21.0).contains(&lon_norm) {
            return Ok(32633);
        }
        if (21.0..33.0).contains(&lon_norm) {
            return Ok(32635);
        }
        if (33.0..42.0).contains(&lon_norm) {
            return Ok(32637);
        }
    }

    let zone = (((lon_norm + 180.0) / 6.0).floor() as i32 + 1).clamp(1, 60) as u16;
    if lat >= 0.0 {
        Ok(32600 + zone)
    } else {
        Ok(32700 + zone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equator_and_standard_zones() {
        assert_eq!(auto_utm_epsg(0.0, 0.0).unwrap(), 32631);
        assert_eq!(auto_utm_epsg(0.0, -0.001).unwrap(), 32731);
        assert_eq!(auto_utm_epsg(-122.4194, 37.7749).unwrap(), 32610); // San Francisco
        assert_eq!(auto_utm_epsg(151.2093, -33.8688).unwrap(), 32756); // Sydney
    }

    #[test]
    fn antimeridian_and_wrapped_longitudes() {
        assert_eq!(auto_utm_epsg(-180.0, 10.0).unwrap(), 32601);
        assert_eq!(auto_utm_epsg(-180.0, -10.0).unwrap(), 32701);
        assert_eq!(auto_utm_epsg(180.0, 10.0).unwrap(), 32660);
        assert_eq!(auto_utm_epsg(180.0, -10.0).unwrap(), 32760);
        assert_eq!(auto_utm_epsg(360.0, 10.0).unwrap(), 32631);
        assert_eq!(auto_utm_epsg(-360.0, -10.0).unwrap(), 32731);
    }

    #[test]
    fn norway_and_svalbard_exceptions() {
        // Bergen, Norway (normally zone 31 by 6° bands, shifted to 32N)
        assert_eq!(auto_utm_epsg(5.3221, 60.3913).unwrap(), 32632);
        // Just west of 3°E stays in zone 31N
        assert_eq!(auto_utm_epsg(2.9, 60.3913).unwrap(), 32631);

        // Svalbard: Longyearbyen (15.63°E, 78.22°N) -> 32633
        assert_eq!(auto_utm_epsg(15.63, 78.22).unwrap(), 32633);
        assert_eq!(auto_utm_epsg(8.5, 78.0).unwrap(), 32631);
        assert_eq!(auto_utm_epsg(25.0, 78.0).unwrap(), 32635);
        assert_eq!(auto_utm_epsg(36.0, 78.0).unwrap(), 32637);
        // Exact upper boundary lat = 84.0 is still UTM (Svalbard)
        assert_eq!(auto_utm_epsg(15.63, 84.0).unwrap(), 32633);
    }

    #[test]
    fn polar_ups_fallbacks() {
        assert_eq!(auto_utm_epsg(0.0, 85.0).unwrap(), 32661);
        assert_eq!(auto_utm_epsg(15.63, 84.01).unwrap(), 32661);
        assert_eq!(auto_utm_epsg(0.0, 90.0).unwrap(), 32661);

        assert_eq!(auto_utm_epsg(0.0, -81.0).unwrap(), 32761);
        assert_eq!(auto_utm_epsg(0.0, -80.01).unwrap(), 32761);
        assert_eq!(auto_utm_epsg(0.0, -90.0).unwrap(), 32761);
        // Exact boundary lat = -80.0 is still UTM South
        assert_eq!(auto_utm_epsg(0.0, -80.0).unwrap(), 32731);
    }

    #[test]
    fn rejects_invalid_coordinates() {
        assert!(matches!(
            auto_utm_epsg(f64::NAN, 0.0),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(0.0, f64::NAN),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(f64::INFINITY, 0.0),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(0.0, 90.1),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(0.0, -90.1),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(720.1, 0.0),
            Err(TmsError::InvalidCoord { .. })
        ));
        assert!(matches!(
            auto_utm_epsg(-720.1, 0.0),
            Err(TmsError::InvalidCoord { .. })
        ));
    }
}
