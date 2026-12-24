//! WGS84 extents of native boxes on rotated-pole grids (#3278).
//!
//! `pure-proj` looks for a pole at one rotated longitude in `[-180°, 180°]` of the raw box and
//! counts its edges as inside. It therefore misses a box on another turn, and widens a box that
//! only touches a pole to every longitude. Rotated boxes are measured here instead.

use crate::{CrsModel, Projection};

/// A pole this close to an edge of a box, in degrees, is on it.
const EDGE_TOLERANCE: f64 = 1e-9;
/// How far a box is pulled in from a pole on its boundary, in degrees (about a centimetre).
const INSET: f64 = 1e-7;

/// Where a geographic pole lies relative to a native box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Pole {
    Outside,
    /// On an edge or corner: the box reaches the pole without going around it.
    Boundary,
    /// Strictly inside, once the box's `x` is moved by this multiple of 360°.
    Inside(f64),
}

/// Locate the north and south geographic poles relative to the native box `[x0, y0, x1, y1]`
/// (ordered) of a rotated-pole CRS.
pub(crate) fn poles(crs: &CrsModel, [x0, y0, x1, y1]: [f64; 4]) -> [Pole; 2] {
    let full_turn = x1 - x0 >= 360.0 - EDGE_TOLERANCE;
    let classify = |lat: f64| {
        let (px, py) = crs.from_lonlat_deg_raw(0.0, lat);
        if !(px.is_finite() && py >= y0 - EDGE_TOLERANCE && py <= y1 + EDGE_TOLERANCE) {
            return Pole::Outside;
        }
        // A grid pole on the geographic pole has no longitude of its own, and only a whole
        // turn of the grid goes around it.
        if py.abs() >= 90.0 - 1e-6 {
            return if full_turn {
                Pole::Inside(0.0)
            } else {
                Pole::Boundary
            };
        }
        let turns = ((x0 - px - EDGE_TOLERANCE) / 360.0).ceil();
        let x = px + 360.0 * turns;
        if x > x1 + EDGE_TOLERANCE {
            Pole::Outside
        } else if y0 + EDGE_TOLERANCE < py
            && py < y1 - EDGE_TOLERANCE
            && (full_turn || (x0 + EDGE_TOLERANCE < x && x < x1 - EDGE_TOLERANCE))
        {
            Pole::Inside(-360.0 * turns)
        } else {
            Pole::Boundary
        }
    };
    [classify(90.0), classify(-90.0)]
}

/// Pull a box that touches a pole just inside it, so the pole no longer lies on its boundary.
pub(crate) fn inset([x0, y0, x1, y1]: [f64; 4]) -> [f64; 4] {
    let dx = if x1 - x0 >= 360.0 - EDGE_TOLERANCE {
        0.0
    } else {
        INSET
    };
    [
        x0 + dx,
        (y0 + INSET).max(-90.0 + INSET),
        x1 - dx,
        (y1 - INSET).min(90.0 - INSET),
    ]
}

/// Total adaptive splits permitted across one edge walk before falling back to full longitude.
const MAX_SUBDIVISIONS: usize = 2048;

/// The boundary of a box as a path in WGS84, with longitude unwrapped along it.
struct Ring<'a> {
    crs: &'a CrsModel,
    /// Maps the coordinates of the path to native ones.
    native: &'a dyn Fn(f64, f64) -> (f64, f64),
    /// Longitude of the last point, continuous along the path.
    lon: Option<f64>,
    min: [f64; 2],
    max: [f64; 2],
    budget: usize,
    exhausted: bool,
}

impl Ring<'_> {
    /// Add the point at `p`, unless the path to it turns too sharply to tell which way round
    /// it went. Returns whether it was added.
    fn push(&mut self, p: (f64, f64), may_refuse: bool) -> bool {
        let (x, y) = (self.native)(p.0, p.1);
        let (lon, lat) = self.crs.to_lonlat_deg_raw(x, y);
        if !(lon.is_finite() && lat.is_finite()) {
            return true;
        }
        let lon = match self.lon {
            Some(last) => {
                let delta = (lon - last + 180.0).rem_euclid(360.0) - 180.0;
                if may_refuse && delta.abs() > 45.0 {
                    return false;
                }
                last + delta
            }
            None => lon,
        };
        self.lon = Some(lon);
        self.min = [self.min[0].min(lon), self.min[1].min(lat)];
        self.max = [self.max[0].max(lon), self.max[1].max(lat)];
        true
    }

    /// Walk from `a` (already added) to `b`, halving steps that swing past a pole.
    fn step(&mut self, a: (f64, f64), b: (f64, f64), depth: u8) {
        if self.push(b, depth < 40) {
            return;
        }
        if self.budget == 0 {
            self.exhausted = true;
            let _ = self.push(b, false);
            return;
        }
        self.budget -= 1;
        let mid = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        self.step(a, mid, depth + 1);
        self.step(mid, b, depth + 1);
    }

    fn line(&mut self, a: (f64, f64), b: (f64, f64)) {
        let length = (b.0 - a.0).abs().max((b.1 - a.1).abs());
        let n = ((length / 2.0).ceil() as usize).clamp(16, 180);
        let mut last = a;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let next = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            self.step(last, next, 0);
            last = next;
        }
    }

    /// Walk an edge of constant `y`, stopping on the meridians through the geographic poles,
    /// where its latitude peaks. `meridian` is one of them.
    fn parallel(&mut self, from: f64, to: f64, y: f64, meridian: f64) {
        let (lo, hi) = (from.min(to), from.max(to));
        let first = meridian + 180.0 * ((lo - meridian) / 180.0).ceil();
        let mut stops = [first, first + 180.0, first + 360.0];
        if from > to {
            stops.reverse();
        }
        let mut last = from;
        for x in stops {
            if x > lo && x < hi {
                self.line((last, y), (x, y));
                last = x;
            }
        }
        self.line((last, y), (to, y));
    }

    /// The envelope of the path, with `west` in `[-180°, 180°)`; `None` if no point was finite.
    fn finish(&self) -> Option<[f64; 4]> {
        let ([mut west, south], [mut east, north]) = (self.min, self.max);
        if !west.is_finite() {
            return None;
        }
        if self.exhausted || east - west >= 360.0 - 1e-6 {
            (west, east) = (-180.0, 180.0);
        } else {
            let turns = 360.0 * ((west + 180.0) / 360.0).floor();
            (west, east) = (west - turns, east - turns);
        }
        Some([west, south, east, north])
    }
}

fn ring<'a>(crs: &'a CrsModel, native: &'a dyn Fn(f64, f64) -> (f64, f64)) -> Ring<'a> {
    Ring {
        crs,
        native,
        lon: None,
        min: [f64::INFINITY; 2],
        max: [f64::NEG_INFINITY; 2],
        budget: MAX_SUBDIVISIONS,
        exhausted: false,
    }
}

/// WGS84 envelope of the edges of `rect` in some other coordinates, such as pixels, that
/// `native` maps to the CRS. For grids that are no native box, and go around no pole. The
/// edges must not pass through a pole, where longitude is undefined.
pub fn wgs84_edge_bounds(
    crs: &CrsModel,
    [x0, y0, x1, y1]: [f64; 4],
    native: &dyn Fn(f64, f64) -> (f64, f64),
) -> Option<[f64; 4]> {
    let mut ring = ring(crs, native);
    ring.push((x0, y0), false);
    ring.line((x0, y0), (x1, y0));
    ring.line((x1, y0), (x1, y1));
    ring.line((x1, y1), (x0, y1));
    ring.line((x0, y1), (x0, y0));
    ring.finish()
}

/// WGS84 bounds of the native box `bbox` of a rotated-pole CRS. All longitudes are covered
/// only if the box goes around a pole; a box that merely touches one still reaches its latitude.
/// `east` exceeds 180° when the box crosses the antimeridian.
///
/// `None` for other projections, and when no edge point is finite.
pub fn rotated_wgs84_bounds(crs: &CrsModel, bbox: [f64; 4]) -> Option<[f64; 4]> {
    if !matches!(crs.projection(), Projection::RotatedPole(_))
        || !bbox.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (x0, x1) = (bbox[0].min(bbox[2]), bbox[0].max(bbox[2]));
    let (y0, y1) = (bbox[1].min(bbox[3]), bbox[1].max(bbox[3]));
    // A turn covers the whole grid.
    let bbox = [x0, y0, x1.min(x0 + 360.0), y1];
    let poles = poles(crs, bbox);
    let [x0, y0, x1, y1] = if poles.contains(&Pole::Boundary) {
        inset(bbox)
    } else {
        [x0, y0.max(-90.0), bbox[2], y1.min(90.0)]
    };

    let identity = |x, y| (x, y);
    let mut ring = ring(crs, &identity);
    let meridian = crs.from_lonlat_deg_raw(0.0, 90.0).0;
    ring.push((x0, y0), false);
    ring.parallel(x0, x1, y0, meridian);
    ring.line((x1, y0), (x1, y1));
    ring.parallel(x1, x0, y1, meridian);
    ring.line((x0, y1), (x0, y0));
    let [mut west, mut south, mut east, mut north] = ring.finish()?;

    for (pole, lat) in poles.into_iter().zip([90.0, -90.0]) {
        if pole == Pole::Outside {
            continue;
        }
        south = south.min(lat);
        north = north.max(lat);
        if matches!(pole, Pole::Inside(_)) {
            (west, east) = (-180.0, 180.0);
        }
    }
    Some([west, south, east, north])
}
