//! Projected geometry on a geographic plane, across the antimeridian and around the poles.
//!
//! An inverse projection returns longitudes in `[-180, 180]`, so the image of a ring that crosses
//! `±180°` jumps by a turn, and that of a ring around a pole does not close. [`Lift`] samples the
//! source edges, follows the longitude continuously along them, and closes a ring that winds
//! around a pole through that pole. The result is an ordinary planar `(lon, lat)` mask that
//! `exactcover` clips, and repeats a turn away, like any other geographic mask (#3273).

use cogzilla_proj::CrsModel;
use exactcover::PolygonMask;

use crate::crs::transform_between;
use crate::error::ZonalError;

type Pt = [f64; 2];

/// Latitudes this close to `±90°` (0.1 mm) are the pole, where longitude has no meaning.
const POLE_LAT: f64 = 90.0 - 1e-9;
/// How far, in pixels, a chord may stray from the curve it replaces.
const TOLERANCE_PX: f64 = 1e-5;

/// `lon` moved by whole turns to within half a turn of `near`.
#[inline]
pub(crate) fn lon_near(lon: f64, near: f64) -> f64 {
    lon + 360.0 * ((near - lon) / 360.0).round()
}

fn sort_by_f64_key(items: &mut [(f64, usize)]) {
    items.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
}

fn is_pole(p: Pt) -> bool {
    p[1].abs() >= POLE_LAT
}

fn even_odd_contains(ring: &[Pt], [x, y]: Pt) -> bool {
    let mut inside = false;
    for (i, a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
            inside = !inside;
        }
    }
    inside
}

fn signed_area(ring: &[Pt]) -> f64 {
    let Some(&[ox, oy]) = ring.first() else {
        return 0.0;
    };
    0.5 * ring
        .windows(2)
        .map(|e| (e[0][0] - ox) * (e[1][1] - oy) - (e[1][0] - ox) * (e[0][1] - oy))
        .sum::<f64>()
}

fn lon_range(path: &[Pt]) -> (f64, f64) {
    path.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p[0]), hi.max(p[0]))
        })
}

fn shifted(path: &[Pt], by: f64) -> Vec<Pt> {
    path.iter().map(|&[x, y]| [x + by, y]).collect()
}

/// The part of a closed ring on one side of the meridian `at` (Sutherland–Hodgman). Pieces left
/// by a concave ring stay joined along the meridian, which encloses no area.
fn clip(ring: &[Pt], at: f64, keep_east: bool) -> Vec<Pt> {
    let inside = |p: Pt| if keep_east { p[0] >= at } else { p[0] <= at };
    let mut out = Vec::with_capacity(ring.len() + 4);
    for (i, &a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        if inside(a) {
            out.push(a);
        }
        if inside(a) != inside(b) {
            out.push([at, a[1] + (at - a[0]) / (b[0] - a[0]) * (b[1] - a[1])]);
        }
    }
    out
}

/// The part of a closed ring between two meridians, if it has any width.
fn clip_between(ring: &[Pt], west: f64, east: f64) -> Option<Vec<Pt>> {
    let part = clip(&clip(ring, west, true), east, false);
    let (lo, hi) = lon_range(&part);
    (part.len() >= 3 && lo < hi).then_some(part)
}

/// The parts of a line between two meridians.
fn clip_line(line: &[Pt], west: f64, east: f64) -> Vec<Vec<Pt>> {
    let mut parts: Vec<Vec<Pt>> = Vec::new();
    for edge in line.windows(2) {
        let ([ax, ay], [bx, by]) = (edge[0], edge[1]);
        if ax.max(bx) < west || ax.min(bx) > east {
            continue;
        }
        // An end between the meridians stays as it is, which covers an edge along a meridian.
        let at = |end: Pt| {
            let c = end[0].clamp(west, east);
            if c == end[0] {
                end
            } else {
                [c, ay + (c - ax) / (bx - ax) * (by - ay)]
            }
        };
        let (a, b) = (at(edge[0]), at(edge[1]));
        match parts.last_mut() {
            Some(part) if part.last() == Some(&a) => part.push(b),
            _ => parts.push(vec![a, b]),
        }
    }
    parts
}

/// The turns by which to move a path so that it reaches `[west, east]`.
fn turns_into(path: &[Pt], west: f64, east: f64) -> std::ops::RangeInclusive<i64> {
    let (lo, hi) = lon_range(path);
    ((west - hi) / 360.0).ceil() as i64..=((east - lo) / 360.0).floor() as i64
}

/// Lay a geographic mask out over the longitudes `[west, east]`, a turn or more, for a grid that
/// does not repeat it a turn away. Each part appears wherever it lies there, cut at the ends, so
/// a window of one turn holds all of the mask exactly once.
pub(crate) fn unroll(mask: &PolygonMask, west: f64, east: f64) -> Result<PolygonMask, ZonalError> {
    let mut polygons = Vec::new();
    for rings in mask.polygons() {
        let Some((exterior, holes)) = rings.split_first() else {
            continue;
        };
        for turn in turns_into(exterior, west, east) {
            let part =
                |ring: &Vec<Pt>| clip_between(&shifted(ring, 360.0 * turn as f64), west, east);
            if let Some(exterior) = part(exterior) {
                polygons.push(
                    std::iter::once(exterior)
                        .chain(holes.iter().filter_map(part))
                        .collect(),
                );
            }
        }
    }
    let mut lines = Vec::new();
    for line in mask.lines() {
        for turn in turns_into(line, west, east) {
            lines.extend(clip_line(&shifted(line, 360.0 * turn as f64), west, east));
        }
    }
    let rings = polygons.iter().map(Vec::len).sum::<usize>() + lines.len();
    if rings > PolygonMask::MAX_RINGS {
        for polygon in &mut polygons {
            join_holes(polygon, west);
            join_holes(polygon, east);
        }
    }
    let middle = 0.5 * (west + east);
    let points: Vec<Pt> = mask
        .points()
        .iter()
        .map(|&[lon, lat]| [lon_near(lon, middle), lat])
        .collect();
    thin(&mut polygons, &mut lines, points.len(), [1.0, 1.0]);
    PolygonMask::from_parts(polygons, lines, points)
}

/// Join the holes of a polygon that were cut at the meridian `at` into as few rings as possible.
/// The path from one to the next runs along the meridian and back the same way, which encloses no
/// area. The engine fills each ring by the even-odd rule, so only holes at separate latitudes,
/// which cannot overlap, share one.
fn join_holes(polygon: &mut Vec<Vec<Pt>>, at: f64) {
    let holes = polygon.split_off(1.min(polygon.len()));
    let mut cut = Vec::new();
    for mut hole in holes {
        let Some(start) = hole.iter().position(|p| p[0] == at) else {
            polygon.push(hole);
            continue;
        };
        hole.rotate_left(start);
        let (south, north) = hole
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[1]), hi.max(p[1]))
            });
        cut.push((south, north, hole));
    }
    let mut order: Vec<(f64, usize)> = cut.iter().enumerate().map(|(i, c)| (c.0, i)).collect();
    sort_by_f64_key(&mut order);
    // Each with the latitude it reaches, its path, and where on the meridian its holes start.
    let mut joined: Vec<(f64, Vec<Pt>, Vec<Pt>)> = Vec::new();
    for (_, idx) in order {
        let (south, north, hole) = (cut[idx].0, cut[idx].1, std::mem::take(&mut cut[idx].2));
        let start = hole[0];
        match joined.iter_mut().find(|ring| ring.0 < south) {
            Some((reach, path, starts)) => {
                *reach = north;
                path.extend(hole);
                path.push(start);
                starts.push(start);
            }
            None => {
                let mut path = hole;
                path.push(start);
                joined.push((north, path, vec![start]));
            }
        }
    }
    polygon.extend(joined.into_iter().map(|(_, mut path, starts)| {
        path.extend(starts.iter().rev().skip(1));
        // The ring closes itself.
        path.pop();
        path
    }));
}

/// Bring a geometry within the engine's vertex limit by leaving out the vertices that stray least
/// from the chord between their neighbours, never two in a row in one pass.
fn thin(polygons: &mut [Vec<Vec<Pt>>], lines: &mut [Vec<Pt>], points: usize, [px, py]: Pt) {
    loop {
        let mut paths: Vec<&mut Vec<Pt>> = polygons
            .iter_mut()
            .flatten()
            .chain(lines.iter_mut())
            .collect();
        let total = points + paths.iter().map(|p| p.len()).sum::<usize>();
        let excess = total.saturating_sub(PolygonMask::MAX_VERTICES);
        let mut spare = Vec::new();
        let mut locs = Vec::new();
        if excess > 0 {
            for (k, path) in paths.iter().enumerate().filter(|(_, p)| p.len() >= 6) {
                for i in (1..path.len() - 1).step_by(2) {
                    let ([ax, ay], [mx, my], [bx, by]) = (path[i - 1], path[i], path[i + 1]);
                    let chord = [(bx - ax) / px, (by - ay) / py];
                    spare.push((stray([(mx - ax) / px, (my - ay) / py], chord), locs.len()));
                    locs.push((k, i));
                }
            }
        }
        if spare.is_empty() {
            // Within the limit, or nothing to leave out: the engine reports the latter.
            return;
        }
        sort_by_f64_key(&mut spare);
        // Only the least of them: the others may be corners.
        spare.truncate(excess.min(spare.len().div_ceil(2)));
        for &(_, loc) in &spare {
            let (k, i) = locs[loc];
            paths[k][i][0] = f64::NAN;
        }
        for path in paths {
            path.retain(|p| !p[0].is_nan());
        }
    }
}

/// Length of a path, with the edge back to its first point if `closed`.
fn length(path: &[Pt], closed: bool) -> f64 {
    let between = |a: Pt, b: Pt| (b[0] - a[0]).hypot(b[1] - a[1]);
    let back = match (path.first(), path.last()) {
        (Some(&first), Some(&last)) if closed => between(last, first),
        _ => 0.0,
    };
    path.windows(2).map(|e| between(e[0], e[1])).sum::<f64>() + back
}

/// Distance of `m` from the segment between the origin and `b`.
fn stray([x, y]: Pt, [dx, dy]: Pt) -> f64 {
    let chord = dx * dx + dy * dy;
    let t = if chord > 0.0 {
        ((x * dx + y * dy) / chord).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (x - t * dx).hypot(y - t * dy)
}

/// Whether all vertices of a ring lie on one line, up to the precision of their coordinates.
pub(crate) fn is_collinear(ring: &[Pt]) -> bool {
    let Some(&[ox, oy]) = ring.first() else {
        return true;
    };
    let reach = |p: &Pt| (p[0] - ox).hypot(p[1] - oy);
    let Some(far) = ring.iter().max_by(|a, b| reach(a).total_cmp(&reach(b))) else {
        return true;
    };
    let length = reach(far);
    if length == 0.0 {
        return true;
    }
    let (ux, uy) = ((far[0] - ox) / length, (far[1] - oy) / length);
    let size = ring.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    ring.iter()
        .all(|p| ((p[0] - ox) * uy - (p[1] - oy) * ux).abs() <= 4.0 * f64::EPSILON * size)
}

/// A path with continuous longitudes.
struct Unwrapped {
    /// Vertices, without the repeated first one of a closed ring. Where the path passes through a
    /// pole it runs along `±90°` from one meridian to the other.
    points: Vec<Pt>,
    /// Longitude gained on returning to the first vertex: a multiple of 360, not zero for a ring
    /// around one pole.
    gain: f64,
    /// Whether the path leaves the branch of its first vertex, or comes close to doing so.
    at_cut: bool,
}

enum LiftError {
    /// The samples exceed the vertex limit at this tolerance.
    TooMany,
    /// Cutting holes at the ends of the turn exceeds the ring limit.
    TooManyRings,
    /// A vertex has no image.
    NotFinite,
    Mask(ZonalError),
}

/// Maps masks from `src` to the longitude/latitude plane of the geographic CRS `dst`.
pub(crate) struct Lift<'a> {
    pub(crate) src: &'a CrsModel,
    pub(crate) dst: &'a CrsModel,
    /// Longitude around which to place the result, so that it and its copies a turn away cover the
    /// half turn on either side.
    pub(crate) center: f64,
    /// Degrees of longitude and latitude per pixel.
    pub(crate) pixel: Pt,
}

/// Whether a mask in the projected CRS `src` may reach a pole or `±180°` of `dst`. Cheap, and errs
/// towards `true`.
pub(crate) fn may_reach_cut(mask: &PolygonMask, src: &CrsModel, dst: &CrsModel) -> bool {
    // A ring around both poles can keep clear of them and of the antimeridian.
    let to_src = transform_between(dst, src);
    let poles = [90.0, -90.0].map(|lat| to_src(0.0, lat));
    let around_pole = |ring: &[Pt]| {
        poles
            .iter()
            .flatten()
            .any(|&(x, y)| x.is_finite() && y.is_finite() && even_odd_contains(ring, [x, y]))
    };
    let to_geo = transform_between(src, dst);
    let near_cut = |path: &[Pt]| {
        let mut b = [f64::INFINITY, f64::NEG_INFINITY];
        for &[x, y] in path {
            let Some((lon, lat)) = to_geo(x, y) else {
                return true;
            };
            if !(lon.abs() < 150.0 && lat.abs() < 80.0) {
                return true;
            }
            b = [b[0].min(lon), b[1].max(lon)];
        }
        b[1] - b[0] > 60.0
    };
    let mut exteriors = mask.polygons().iter().filter_map(|p| p.first());
    exteriors.any(|ring| near_cut(ring) || around_pole(ring))
        || mask.lines().iter().any(|line| near_cut(line))
}

impl Lift<'_> {
    /// The mask in continuous `(lon, lat)`, or `None` when it stays clear of the poles and the
    /// antimeridian, so that mapping it point by point is right (unless `always`).
    pub(crate) fn mask(
        &self,
        mask: &PolygonMask,
        always: bool,
    ) -> Result<Option<PolygonMask>, ZonalError> {
        match self.reaches_cut(mask) {
            Ok(reaches) if !reaches && !always => return Ok(None),
            Err(LiftError::NotFinite) if !always => return Ok(None),
            _ => {}
        }
        // Follow the curves as closely as the engine's vertex limit allows.
        let mut tolerance = TOLERANCE_PX;
        let mut spare_holes = false;
        loop {
            match self.build(mask, tolerance, spare_holes) {
                Ok(lifted) => return Ok(Some(lifted)),
                Err(LiftError::TooManyRings) if !spare_holes => spare_holes = true,
                Err(LiftError::TooManyRings) => {
                    return Err(ZonalError::GeometryTooComplex {
                        what: "ring count of a geometry at a pole or the antimeridian",
                        limit: PolygonMask::MAX_RINGS,
                    });
                }
                Err(LiftError::TooMany) if tolerance.is_finite() => {
                    tolerance = if tolerance > 1e6 {
                        f64::INFINITY
                    } else {
                        tolerance * 8.0
                    };
                }
                Err(LiftError::TooMany) => {
                    return Err(ZonalError::GeometryTooComplex {
                        what: "vertex count of a geometry at a pole or the antimeridian",
                        limit: PolygonMask::MAX_VERTICES,
                    });
                }
                Err(LiftError::NotFinite) => {
                    return Err(ZonalError::InvalidInput(
                        "reprojected coordinates are non-finite".into(),
                    ));
                }
                Err(LiftError::Mask(e)) => return Err(e),
            }
        }
    }

    fn reaches_cut(&self, mask: &PolygonMask) -> Result<bool, LiftError> {
        for ring in mask.polygons().iter().filter_map(|p| p.first()) {
            if self.unwrap(ring, true, f64::INFINITY, 0.0)?.at_cut
                || self.poles_in(ring) == (true, true)
            {
                return Ok(true);
            }
        }
        for line in mask.lines() {
            if self.unwrap(line, false, f64::INFINITY, 0.0)?.at_cut {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// With `spare_holes`, each polygon that spans a turn is cut where that splits the fewest
    /// holes, instead of half a turn from the centre.
    fn build(
        &self,
        mask: &PolygonMask,
        tolerance: f64,
        spare_holes: bool,
    ) -> Result<PolygonMask, LiftError> {
        let mut vertices = mask.points().len();
        let mut within_limit = |n: usize| {
            vertices += n;
            // The last resort is to leave out vertices, below.
            if tolerance.is_finite() && vertices > PolygonMask::MAX_VERTICES {
                return Err(LiftError::TooMany);
            }
            Ok(())
        };
        let mut polygons = Vec::with_capacity(mask.polygons().len());
        for rings in mask.polygons() {
            let polygon = self.polygon(rings, tolerance, spare_holes)?;
            within_limit(polygon.iter().map(Vec::len).sum())?;
            polygons.push(polygon);
        }
        let mut lines = Vec::with_capacity(mask.lines().len());
        for line in mask.lines() {
            let path = self.unwrap(line, false, tolerance, 0.0)?.points;
            // Going along ±90° takes no distance: leave that out instead of touching its cells.
            let parts = path.split(|p| is_pole(*p)).collect::<Vec<_>>();
            let mut from = 0;
            for part in parts {
                let to = from + part.len();
                let end = (to + 1).min(path.len());
                let start = from.saturating_sub(1);
                if !part.is_empty() && end - start >= 2 {
                    let part = self.centered(&path[start..end]);
                    within_limit(part.len())?;
                    lines.push(part);
                }
                from = to + 1;
            }
        }
        let to_geo = transform_between(self.src, self.dst);
        let mut points = Vec::with_capacity(mask.points().len());
        for &[x, y] in mask.points() {
            let (lon, lat) = to_geo(x, y).ok_or(LiftError::NotFinite)?;
            points.push([lon_near(lon, self.center), lat]);
        }
        if polygons.iter().map(Vec::len).sum::<usize>() + lines.len() > PolygonMask::MAX_RINGS {
            return Err(LiftError::TooManyRings);
        }
        thin(&mut polygons, &mut lines, points.len(), self.pixel);
        PolygonMask::from_parts(polygons, lines, points).map_err(LiftError::Mask)
    }

    /// Move a path by whole turns so its middle lies in `(center - 180, center + 180]`. Rounding
    /// must not decide where a path centred on that seam goes.
    fn centered(&self, path: &[Pt]) -> Vec<Pt> {
        let (lo, hi) = lon_range(path);
        let turns = ((0.5 * (lo + hi) - 1e-6 - self.center) / 360.0).round();
        shifted(path, -360.0 * turns)
    }

    fn polygon(
        &self,
        rings: &[Vec<Pt>],
        tolerance: f64,
        spare_holes: bool,
    ) -> Result<Vec<Vec<Pt>>, LiftError> {
        struct Lifted<'r> {
            source: &'r [Pt],
            path: Unwrapped,
            /// A ring around both poles does not wind, but its image encloses what lies outside.
            around_both: bool,
        }
        let size = rings.first().map_or(0.0, |r| length(r, true));
        let mut rings = rings
            .iter()
            .map(|source| {
                let path = self.unwrap(source, true, tolerance, size)?;
                let around_both = path.gain == 0.0 && self.poles_in(source) == (true, true);
                Ok(Lifted {
                    source,
                    path,
                    around_both,
                })
            })
            .collect::<Result<Vec<_>, LiftError>>()?;
        if rings.is_empty() {
            return Ok(Vec::new());
        }
        // A hole around both poles too leaves the band between the rings. On this plane the
        // image of the hole is the exterior of that band and the image of the exterior its hole.
        // Such holes nest at most by overlapping, when the largest has the smallest image.
        if rings[0].around_both {
            let image = |r: &Lifted<'_>| signed_area(&r.path.points).abs();
            let hole = (1..rings.len())
                .filter(|&i| rings[i].around_both)
                .min_by(|&i, &j| image(&rings[i]).total_cmp(&image(&rings[j])));
            if let Some(hole) = hole {
                let mut index = 0;
                rings.retain(|r| {
                    index += 1;
                    index == 1 || index == hole + 1 || !r.around_both
                });
                let hole = (1..rings.len())
                    .find(|&i| rings[i].around_both)
                    .unwrap_or(0);
                rings.swap(0, hole);
                for ring in &mut rings {
                    ring.around_both = false;
                }
            }
        }
        let (outer, holes) = (&rings[0], &rings[1..]);
        let whole_turn = outer.around_both || outer.path.gain != 0.0;
        // The grid lies within half a turn of the centre. Moved by a turn either way, a turn that
        // starts anywhere in the one before the centre still covers it, without gap or overlap.
        let west = if spare_holes && whole_turn {
            let loops = rings.iter().filter(|r| r.path.gain == 0.0);
            clearest_meridian(
                loops.map(|r| lon_range(&r.path.points)),
                self.center - 360.0,
            )
        } else {
            self.center - 180.0
        };
        let mut out = if outer.around_both {
            let (w, e) = (west, west + 360.0);
            let mut out = vec![vec![[w, -90.0], [e, -90.0], [e, 90.0], [w, 90.0]]];
            out.extend(self.copies(&outer.path.points, west));
            out
        } else if whole_turn {
            // Never promote a hole to the exterior when clipping leaves nothing of the latter.
            match self.cap(outer.source, &outer.path, west) {
                Some(cap) => vec![cap],
                None => return Ok(Vec::new()),
            }
        } else {
            vec![self.centered(&outer.path.points)]
        };
        for hole in holes {
            if hole.path.gain != 0.0 {
                out.extend(self.cap(hole.source, &hole.path, west));
            } else if whole_turn {
                out.extend(self.copies(&hole.path.points, west));
            } else {
                let moved = align(&hole.path.points, &out[0]);
                out.push(moved);
            }
        }
        if out[0].len() < 3 {
            return Ok(Vec::new());
        }
        out.retain(|ring| ring.len() >= 3);
        Ok(out)
    }

    /// Every copy of a ring, a turn apart, clipped to the turn from `west`.
    fn copies(&self, ring: &[Pt], west: f64) -> Vec<Vec<Pt>> {
        let east = west + 360.0;
        turns_into(ring, west, east)
            .filter_map(|turn| clip_between(&shifted(ring, 360.0 * turn as f64), west, east))
            .collect()
    }

    /// The turn from `west` of the cap between a ring that winds around a pole and that pole.
    fn cap(&self, source: &[Pt], ring: &Unwrapped, west: f64) -> Option<Vec<Pt>> {
        let pole = match self.poles_in(source) {
            (true, false) => 90.0,
            (false, true) => -90.0,
            // The pole is on the ring or has no regular image. The interior lies to the left of a
            // counterclockwise ring, which is north of it when it runs east.
            _ => {
                let mut closed = source.to_vec();
                closed.extend(source.first());
                90.0 * (signed_area(&closed) * ring.gain).signum()
            }
        };
        // One period of the boundary, eastward.
        let mut period = ring.points.clone();
        if ring.gain < 0.0 {
            period.reverse();
            if let Some(end) = period.pop() {
                period.insert(0, [end[0] + ring.gain, end[1]]);
            }
        }
        let gain = ring.gain.abs();
        let start = period[0];
        // Repeat it until every copy that reaches the window is there and both ends lie outside.
        let (lo, hi) = lon_range(&period);
        let first = ((west - hi) / gain)
            .ceil()
            .min(((west - start[0]) / gain).floor()) as i64;
        let last = ((west + 360.0 - lo) / gain)
            .floor()
            .max(((west + 360.0 - start[0]) / gain).ceil() - 1.0) as i64;
        let mut path = Vec::new();
        for turn in first..=last {
            path.extend(shifted(&period, gain * turn as f64));
        }
        let (from, to) = (
            start[0] + gain * first as f64,
            start[0] + gain * (last + 1) as f64,
        );
        path.extend([[to, start[1]], [to, pole], [from, pole]]);
        clip_between(&path, west, west + 360.0)
    }

    /// Whether a source ring encloses the north and the south pole. Only a pole that the
    /// projection maps to a point with a neighbourhood around it counts, not one it stretches to
    /// a line or puts on the rim of the map.
    fn poles_in(&self, ring: &[Pt]) -> (bool, bool) {
        let to_src = transform_between(self.dst, self.src);
        let inside = |lat: f64| {
            let finite = |lon: f64, lat: f64| {
                to_src(lon, lat)
                    .filter(|p| p.0.is_finite() && p.1.is_finite())
                    .map(|(x, y)| [x, y])
            };
            finite(0.0, lat).is_some_and(|pole| {
                even_odd_contains(ring, pole)
                    && (0..8)
                        .map(|i| finite(f64::from(i) * 45.0 - 180.0, lat * 0.999))
                        .collect::<Option<Vec<_>>>()
                        .is_some_and(|around| even_odd_contains(&around, pole))
            })
        };
        (inside(90.0), inside(-90.0))
    }

    /// Image of a path with continuous longitudes, its edges subdivided to `tolerance` pixels.
    /// `size` is the length of the exterior that the path is a hole in, if any.
    fn unwrap(
        &self,
        path: &[Pt],
        closed: bool,
        tolerance: f64,
        size: f64,
    ) -> Result<Unwrapped, LiftError> {
        let samples = self.sample(path, closed, tolerance, size)?;
        // Start where longitude is defined.
        let Some(start) = samples.iter().position(|&p| !is_pole(p)) else {
            return Ok(Unwrapped {
                points: samples,
                gain: 0.0,
                at_cut: true,
            });
        };
        let n = samples.len();
        let first = samples[start];
        let mut lon = first[0];
        let mut points = Vec::with_capacity(n + 4);
        let mut at_cut = start != 0;
        let mut pole = None;
        let mut visit = |p: Pt, points: &mut Vec<Pt>| {
            if is_pole(p) {
                at_cut = true;
                if pole.is_none() {
                    points.push([lon, 90f64.copysign(p[1])]);
                }
                pole = Some(90f64.copysign(p[1]));
                return;
            }
            let next = lon_near(p[0], lon);
            at_cut |= next != p[0] || p[0].abs() > 179.0;
            if let Some(lat) = pole.take() {
                points.push([next, lat]);
            }
            lon = next;
            points.push([next, p[1]]);
        };
        if closed {
            for i in 0..=n {
                visit(samples[(start + i) % n], &mut points);
            }
            points.pop();
        } else {
            // A line that starts at the pole leaves it along the meridian of its next vertex.
            if start > 0 {
                points.push([first[0], 90f64.copysign(samples[0][1])]);
            }
            for &p in &samples[start..] {
                visit(p, &mut points);
            }
        }
        let gain = if closed { lon - first[0] } else { 0.0 };
        Ok(Unwrapped {
            points,
            gain: 360.0 * (gain / 360.0).round(),
            at_cut,
        })
    }

    /// Raw images of the points of a path. A closed one does not repeat its first point.
    fn sample(
        &self,
        path: &[Pt],
        closed: bool,
        tolerance: f64,
        size: f64,
    ) -> Result<Vec<Pt>, LiftError> {
        let to_geo = transform_between(self.src, self.dst);
        let map = |[x, y]: Pt| {
            to_geo(x, y)
                .filter(|p| p.0.is_finite() && p.1.is_finite())
                .map(|(lon, lat)| [lon, lat])
        };
        let mut ends = path.to_vec();
        ends.dedup();
        if closed && ends.first() != ends.last() {
            ends.extend(path.first());
        }
        let size = size.max(length(&ends, false));
        let mut a = match ends.first() {
            Some(&p) => (p, map(p).ok_or(LiftError::NotFinite)?),
            None => return Ok(Vec::new()),
        };
        let mut out = vec![a.1];
        for edge in ends.windows(2) {
            let b = (edge[1], map(edge[1]).ok_or(LiftError::NotFinite)?);
            // A long edge can turn by more than 180°, which its ends do not show. At most 64
            // edges of a path are this long, and none of a hole that is small in its exterior:
            // thousands of those would use up the vertex limit. The first split of the others only guards against curves whose
            // midpoint happens to lie on the chord; a finely drawn path has no such edges.
            let levels = if length(edge, false) * 64.0 >= size {
                4
            } else {
                u32::from(tolerance.is_finite() && path.len() <= 1024)
            };
            self.subdivide(a, b, 0, levels, tolerance, &map, &mut out)?;
            a = b;
        }
        if closed && out.len() > 1 {
            out.pop();
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn subdivide(
        &self,
        a: (Pt, Pt),
        b: (Pt, Pt),
        depth: u32,
        levels: u32,
        tolerance: f64,
        map: &impl Fn(Pt) -> Option<Pt>,
        out: &mut Vec<Pt>,
    ) -> Result<(), LiftError> {
        let mid = [a.0[0].midpoint(b.0[0]), a.0[1].midpoint(b.0[1])];
        if depth < 48
            && mid != a.0
            && mid != b.0
            && let Some(m) = map(mid)
            && (depth < levels || self.bends(a.1, m, b.1, depth, tolerance))
        {
            self.subdivide(a, (mid, m), depth + 1, levels, tolerance, map, out)?;
            return self.subdivide((mid, m), b, depth + 1, levels, tolerance, map, out);
        }
        // Without a tolerance, a path has at most 64 * 16 samples more than vertices, and some
        // where it passes a pole. [`thin`] then leaves out the excess.
        let limit = if tolerance.is_finite() { 1 } else { 2 } * PolygonMask::MAX_VERTICES;
        if out.len() >= limit {
            return Err(LiftError::TooMany);
        }
        out.push(b.1);
        Ok(())
    }

    /// Whether to split a piece of an edge with image `a -> b` and the image `m` of its midpoint.
    fn bends(&self, mut a: Pt, m: Pt, mut b: Pt, depth: u32, tolerance: f64) -> bool {
        match (is_pole(a), is_pole(b)) {
            (true, _) => a[0] = b[0],
            (false, true) => b[0] = a[0],
            (false, false) if is_pole(m) => return true,
            (false, false) => {}
        }
        let turn = lon_near(b[0], a[0]) - a[0];
        // Passing close to a pole: find out on which side.
        if turn.abs() > 90.0 {
            return true;
        }
        if depth >= 16 || is_pole(m) {
            return false;
        }
        let [px, py] = self.pixel;
        let (dx, dy) = (turn / px, (b[1] - a[1]) / py);
        let (x, y) = ((lon_near(m[0], a[0]) - a[0]) / px, (m[1] - a[1]) / py);
        stray([x, y], [dx, dy]) > tolerance
    }
}

/// The middle of the widest gap in the turn from `start` whose meridians cross the fewest of the
/// given longitude ranges.
fn clearest_meridian(ranges: impl Iterator<Item = (f64, f64)>, start: f64) -> f64 {
    let mut crossed = 0i64;
    // Tag encodes delta + 1: 0 => -1, 1 => 0, 2 => +1.
    let mut events: Vec<(f64, usize)> = vec![(360.0, 1)];
    // A range of a turn or more crosses every meridian.
    for (lo, hi) in ranges.filter(|(lo, hi)| hi - lo < 360.0) {
        let from = (lo - start).rem_euclid(360.0);
        let to = from + (hi - lo);
        events.push((from, 2));
        if to > 360.0 {
            crossed += 1;
            events.push((to - 360.0, 0));
        } else {
            events.push((to, 0));
        }
    }
    sort_by_f64_key(&mut events);
    let mut best = (i64::MAX, 0.0, 180.0);
    let mut from = 0.0;
    for (to, tag) in events {
        let width = to - from;
        // Round-off can leave a sliver between ranges that touch.
        if width > 1e-9 && (crossed < best.0 || crossed == best.0 && width > best.1) {
            best = (crossed, width, 0.5 * (from + to));
        }
        crossed += tag as i64 - 1;
        from = to;
    }
    start + best.2
}

/// Move a hole by whole turns to where the most of its vertices lie in the exterior.
fn align(hole: &[Pt], exterior: &[Pt]) -> Vec<Pt> {
    let ((lo, hi), (west, east)) = (lon_range(hole), lon_range(exterior));
    let first = ((west - hi) / 360.0).ceil() as i64;
    let last = ((east - lo) / 360.0).floor() as i64;
    let best = if first >= last {
        first
    } else {
        (first..=last)
            .max_by_key(|&turn| {
                let by = 360.0 * turn as f64;
                hole.iter()
                    .filter(|p| even_odd_contains(exterior, [p[0] + by, p[1]]))
                    .count()
            })
            .unwrap_or(first)
    };
    shifted(hole, 360.0 * best as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holes_cut_at_a_meridian_share_a_ring_unless_they_overlap() {
        let hole = |west: f64, south: f64, north: f64| {
            let (w, e) = (west, west + 2.0);
            vec![[e, south], [e, north], [w, north], [w, south]]
        };
        let exterior = vec![[0.0, 0.0], [90.0, 0.0], [90.0, 90.0], [0.0, 90.0]];
        let inland = hole(5.0, 1.0, 2.0);
        let mut polygon = vec![
            exterior.clone(),
            hole(0.0, 50.0, 60.0),
            hole(0.0, 10.0, 20.0),
            inland.clone(),
            hole(0.0, 30.0, 40.0),
            hole(0.0, 35.0, 45.0),
        ];
        join_holes(&mut polygon, 0.0);
        assert_eq!(polygon.len(), 4);
        assert_eq!(polygon[..2], [exterior, inland]);
        // Joining keeps the area, 20 for each hole: three in one ring and one in the other.
        let mut areas: Vec<f64> = polygon[2..].iter().map(|r| signed_area(r).abs()).collect();
        areas.sort_by(f64::total_cmp);
        assert!((areas[1] / areas[0] - 3.0).abs() < 1e-12, "{areas:?}");
    }
}
