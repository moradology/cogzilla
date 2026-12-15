//! Raster connectivity is independent of the longitude convention used by the CRS.

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum AxisTopology {
    #[default]
    Bounded,
    /// Period in CRS units. The last stored sample may duplicate the first.
    Periodic { period: f64, unique_samples: usize },
}

impl AxisTopology {
    pub fn unique_samples(self) -> Option<usize> {
        match self {
            Self::Periodic { unique_samples, .. } if unique_samples > 0 => Some(unique_samples),
            _ => None,
        }
    }

    /// Resolve a signed stencil tap, leaving bounded taps for ordinary clipping.
    #[inline]
    pub fn resolve_index(self, x: i64) -> i64 {
        match self.unique_samples().and_then(|n| i64::try_from(n).ok()) {
            Some(n) if x < 0 || x >= n => x.rem_euclid(n),
            _ => x,
        }
    }

    /// Signed distance between nearby pixel coordinates on the same local branch.
    #[inline]
    pub fn local_delta(self, from: f64, to: f64) -> f64 {
        let delta = to - from;
        if let Some(n) = self.unique_samples() {
            let n = n as f64;
            if delta.abs() > n * 0.5 {
                return delta - n * (delta / n).round();
            }
        }
        delta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisDirection {
    Ascending,
    Descending,
}

/// Native longitude axis in storage order. Longitude normalization (including
/// the #862 half-cell clamp) happens before mapping to this pixel axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongitudeAxis {
    pub direction: AxisDirection,
    pub topology: AxisTopology,
}

impl LongitudeAxis {
    /// Outer edges and first/last sample centres in degrees, in storage order.
    pub fn from_samples(edges: [f64; 2], centers: [f64; 2], width: usize) -> Self {
        let [first, last] = edges;
        let direction = if first > last {
            AxisDirection::Descending
        } else {
            AxisDirection::Ascending
        };
        let span = (last - first).abs();
        let cell = span / width.max(1) as f64;
        // Require a full turn, not merely a regional axis in a shifted domain.
        // Pixel-centred ±180 grids retain their bounded half-cell clamp (#862).
        let full = |s: f64| (s - 360.).abs() <= (1e-3 * cell).max(1e-6);
        let center_tol = (1e-3 * cell).max(1e-9);
        let unique_samples = if width > 1 && full((centers[1] - centers[0]).abs()) {
            width - 1
        } else if full(span) && !centers.iter().any(|x| (x.abs() - 180.).abs() <= center_tol) {
            width
        } else {
            0
        };
        let topology = if unique_samples > 0 {
            AxisTopology::Periodic {
                period: 360.,
                unique_samples,
            }
        } else {
            AxisTopology::Bounded
        };
        Self {
            direction,
            topology,
        }
    }

    /// Map an edge-based pixel coordinate to the half-open sampling interval.
    /// On descending grids the western edge maps to the exclusive end.
    #[inline]
    pub fn pixel(self, col: f64) -> f64 {
        let Some(n) = self.topology.unique_samples() else {
            return col;
        };
        let n = n as f64;
        if self.direction == AxisDirection::Descending && col == n {
            return 0.;
        }
        if col < 0. || col >= n {
            col.rem_euclid(n).min(n.next_down())
        } else {
            col
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodicity_is_distinct_from_domain_and_direction() {
        let axis = LongitudeAxis::from_samples([360., 0.], [270., 90.], 2);
        assert_eq!(axis.direction, AxisDirection::Descending);
        assert_eq!(axis.pixel(2.), 0.);
        assert_eq!(axis.topology.resolve_index(-1), 1);
        assert_eq!(axis.topology.local_delta(1.75, 0.25), 0.5);
        assert_eq!(
            LongitudeAxis::from_samples([220., 260.], [230., 250.], 2).topology,
            AxisTopology::Bounded
        );
        // Float32 0.1° global axis (e.g. IMERG): extrapolated edges have ~1e-5 drift.
        let lo = -179.95_f32 as f64;
        let hi = 179.95_f32 as f64;
        let f32_axis = LongitudeAxis::from_samples([lo - 0.05, hi + 0.05], [lo, hi], 3600);
        assert_eq!(
            f32_axis.topology,
            AxisTopology::Periodic {
                period: 360.,
                unique_samples: 3600,
            }
        );
        assert_eq!(
            LongitudeAxis::from_samples([-180.125, 179.875], [-180., 179.75], 1440).topology,
            AxisTopology::Bounded
        );
        let duplicate = LongitudeAxis::from_samples([-45., 405.], [0., 360.], 5);
        assert_eq!(duplicate.topology.unique_samples(), Some(4));
        assert_eq!(duplicate.topology.resolve_index(4), 0);
    }
}
