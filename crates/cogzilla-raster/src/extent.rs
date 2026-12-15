//! Circular WGS84 coverage. Only split longitudes at planar algorithm boundaries.
use crate::LonSpan;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatitudeRange {
    south: f64,
    north: f64,
}

impl LatitudeRange {
    pub fn new(south: f64, north: f64) -> Option<Self> {
        (-90.0 <= south && south <= north && north <= 90.0).then_some(Self { south, north })
    }
    pub fn south(self) -> f64 {
        self.south
    }
    pub fn north(self) -> f64 {
        self.north
    }
}

/// Closed intervals in ascending order, with no gap filled across Greenwich.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LongitudeSegments {
    One([f64; 2]),
    Two([f64; 2], [f64; 2]),
}

impl IntoIterator for LongitudeSegments {
    type Item = [f64; 2];
    type IntoIter = std::iter::Flatten<std::array::IntoIter<Option<Self::Item>, 2>>;
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::One(a) => [Some(a), None],
            Self::Two(a, b) => [Some(a), Some(b)],
        }
        .into_iter()
        .flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wgs84Extent {
    longitude: LonSpan,
    latitude: LatitudeRange,
    // Retain the supplied eastern endpoint. Reconstructing it by adding the
    // rounded span can shrink a closed query and wrongly prune a touching row.
    east: f64,
}

impl Wgs84Extent {
    pub fn from_bounds([west, south, east, north]: [f64; 4]) -> Option<Self> {
        let latitude = LatitudeRange::new(south, north)?;
        let longitude = LonSpan::from_west_east(west, east)?;
        let east = if longitude == LonSpan::GLOBE {
            180.0
        } else {
            let end = east % 360.0;
            if end.abs() == 180.0 {
                if longitude.width() == 0.0 && west % 360.0 != 180.0 {
                    -180.0
                } else {
                    180.0
                }
            } else if end > 180.0 {
                end - 360.0
            } else if end < -180.0 {
                end + 360.0
            } else {
                end
            }
        };
        Some(Self {
            longitude,
            latitude,
            east,
        })
    }

    pub fn longitude(self) -> LonSpan {
        self.longitude
    }
    pub fn latitude(self) -> LatitudeRange {
        self.latitude
    }

    /// RFC 7946 order. A west edge greater than east denotes a crossing.
    pub fn to_array(self) -> [f64; 4] {
        let west = if self.longitude.width() == 0.0 {
            self.east
        } else {
            self.longitude.west()
        };
        [west, self.latitude.south, self.east, self.latitude.north]
    }

    pub fn segments(self) -> LongitudeSegments {
        let [west, _, east, _] = self.to_array();
        if west > east {
            LongitudeSegments::Two([-180.0, east], [west, 180.0])
        } else {
            LongitudeSegments::One([west, east])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn circular_and_degenerate_extents() {
        let extent = |w, e| Wgs84Extent::from_bounds([w, -20., e, -10.]).unwrap();
        assert_eq!(
            extent(170., 190.).segments(),
            LongitudeSegments::Two([-180., -170.], [170., 180.])
        );
        assert_eq!(
            extent(0., 360.).segments(),
            LongitudeSegments::One([-180., 180.])
        );
        assert_eq!(
            extent(180., 180.).segments(),
            LongitudeSegments::One([180., 180.])
        );
        assert_eq!(extent(-170., 0.001).to_array()[2], 0.001);
        assert!(LatitudeRange::new(10., -10.).is_none());
        assert!(LatitudeRange::new(-90., f64::NAN).is_none());
    }
}
