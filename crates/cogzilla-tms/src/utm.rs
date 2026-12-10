use cogzilla_proj::normalize_geographic_lon;

use crate::TmsError;

/// Select the standard WGS84 UTM or UPS EPSG code for a geographic `(lon, lat)` in degrees.
///
/// Implements the MGRS / NATO standard:
/// - Rejects non-finite coordinates, `|lat| > 90°`, or `|lon| > 720°`.
/// - Wraps longitudes within `[-720°, 720°]` into `[-180°, 180°]` via [`normalize_geographic_lon`].
/// - Polar UPS fallbacks: `lat >= 84°` -> `EPSG:32661` (UPS North), `lat < -80°` -> `EPSG:32761` (UPS South).
/// - Southern Norway (`56° <= lat < 64°`, `3° <= lon < 12°`) -> `EPSG:32632` (zone 32N).
/// - Svalbard (`72° <= lat < 84°`): `[0°, 9°) -> 32631`, `[9°, 21°) -> 32633`,
///   `[21°, 33°) -> 32635`, `[33°, 42°) -> 32637`.
/// - Standard WGS84 UTM zones `1..=60` (`lon = +180°` clamped to zone `60`):
///   `32600 + zone` for `lat >= 0°` and `32700 + zone` for `lat < 0°`.
pub fn auto_utm_epsg(lon: f64, lat: f64) -> Result<u32, TmsError> {
    if !lat.is_finite() || lat.abs() > 90.0 {
        return Err(TmsError::InvalidCoord { lon, lat });
    }
    let Some(lon_norm) = normalize_geographic_lon(lon) else {
        return Err(TmsError::InvalidCoord { lon, lat });
    };

    if lat >= 84.0 {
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
    if (72.0..84.0).contains(&lat) {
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

    let zone = ((lon_norm.floor() as i32 + 180) / 6 + 1).min(60) as u32;
    if lat >= 0.0 {
        Ok(32600 + zone)
    } else {
        Ok(32700 + zone)
    }
}

#[cfg(test)]
mod tests;
