//! Bitset sample-grid coverage tracking for incremental footprint scanning.
//!
//! Tracks which sample points of a target area (`cols × rows`, optionally spaced evenly in
//! Web Mercator `y` rather than latitude) have been covered by successive polygonal footprints,
//! allowing callers to stop scanning once every sample is covered.
// Retained from exactcover 0.2 for incremental catalog pruning.

use exactcover::Polygon;

/// The sample points of a request: `cols` by `rows` over the bounding box of its geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleGrid {
    /// Number of sample columns.
    pub cols: u32,
    /// Number of sample rows.
    pub rows: u32,
    /// Rows are evenly spaced in Web Mercator `y`, as a map tile's are, not in latitude.
    pub mercator_rows: bool,
}

impl SampleGrid {
    /// The largest side a grid may have.
    pub const MAX_SIDE: u32 = 4096;

    /// The grid for a picture of `width` by `height` pixels: five samples a side per pixel
    /// where that fits, else three, else one. An odd count puts a sample on each pixel
    /// centre. `None` for a picture too large to sample once per pixel.
    pub fn for_image(width: u32, height: u32, mercator_rows: bool) -> Option<Self> {
        let side = width.max(height);
        if width == 0 || height == 0 {
            return None;
        }
        let factor = [5u32, 3, 1]
            .into_iter()
            .find(|f| side.saturating_mul(*f) <= Self::MAX_SIDE)?;
        Some(Self {
            cols: width * factor,
            rows: height * factor,
            mercator_rows,
        })
    }
}

/// The samples of a request and which of them a footprint has covered so far.
#[derive(Debug)]
pub struct SampleCoverage {
    cols: usize,
    words_per_row: usize,
    west: f64,
    /// Width of a column in degrees.
    dx: f64,
    /// Latitude of each row's samples, north to south.
    row_lat: Vec<f64>,
    /// Samples of the request no footprint holds yet.
    open: Vec<u64>,
    scratch: Vec<u64>,
    crossings: Vec<f64>,
    remaining: usize,
}

impl SampleCoverage {
    /// `None` when the area holds no sample: it is empty, contains non-finite coordinates, or is
    /// thinner than the grid.
    pub fn new(area: &[Polygon], grid: SampleGrid) -> Option<Self> {
        let [west, south, east, north] = finite_bounds(area.iter().flatten().flatten())?;
        let (cols, rows) = (grid.cols as usize, grid.rows as usize);
        let sized = cols > 0
            && rows > 0
            && grid.cols <= SampleGrid::MAX_SIDE
            && grid.rows <= SampleGrid::MAX_SIDE;
        let dx = (east - west) / cols as f64;
        let bounded = east > west
            && north > south
            && (east - west).is_finite()
            && (north - south).is_finite()
            && dx.is_finite()
            && dx > 0.0;
        if !(sized && bounded) {
            return None;
        }
        let mercator_y = |lat: f64| {
            (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0)
                .tan()
                .ln()
        };
        let (top, bottom) = (mercator_y(north), mercator_y(south));
        let row_lat: Vec<f64> = if grid.mercator_rows && top.is_finite() && bottom.is_finite() {
            (0..rows)
                .map(|r| {
                    let frac = (r as f64 + 0.5) / rows as f64;
                    let y = top - frac * (top - bottom);
                    (2.0 * y.exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
                })
                .collect()
        } else {
            (0..rows)
                .map(|r| {
                    let frac = (r as f64 + 0.5) / rows as f64;
                    north - frac * (north - south)
                })
                .collect()
        };
        let words_per_row = cols.div_ceil(64);
        let mut this = Self {
            cols,
            words_per_row,
            west,
            dx,
            row_lat,
            open: vec![0; words_per_row * rows],
            scratch: vec![0; words_per_row * rows],
            crossings: Vec::new(),
            remaining: 0,
        };
        // The request's own samples: all of them for a box, else those inside its outline.
        if is_box(area, [west, south, east, north]) {
            for row in this.scratch.chunks_exact_mut(words_per_row) {
                set_bits(row, 0, cols);
            }
        } else {
            this.rasterize(area, false);
        }
        std::mem::swap(&mut this.open, &mut this.scratch);
        this.remaining = this.open.iter().map(|w| w.count_ones() as usize).sum();
        (this.remaining > 0).then_some(this)
    }

    /// Take a footprint. Returns how many samples it is the first to hold.
    pub fn add(&mut self, footprint: &[Polygon]) -> usize {
        let Some((first, last)) = self.rasterize(footprint, true) else {
            return 0;
        };
        let mut gained = 0;
        for i in first * self.words_per_row..(last + 1) * self.words_per_row {
            let fresh = self.scratch[i] & self.open[i];
            gained += fresh.count_ones() as usize;
            self.open[i] &= !fresh;
            self.scratch[i] = 0;
        }
        self.remaining -= gained;
        gained
    }

    /// Remaining uncovered samples in the grid.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Every sample of the request is held by some footprint.
    pub fn is_full(&self) -> bool {
        self.remaining == 0
    }

    fn rasterize(&mut self, polygons: &[Polygon], only_open: bool) -> Option<(usize, usize)> {
        let rows = self.row_lat.len();
        let mut touched: Option<(usize, usize)> = None;
        for polygon in polygons {
            let Some([left, bottom, right, top]) = finite_bounds(polygon.iter().flatten()) else {
                continue;
            };
            if top <= bottom || right <= left {
                continue;
            }
            let first = self.row_lat.partition_point(|lat| *lat >= top);
            let end = self.row_lat.partition_point(|lat| *lat >= bottom);
            let column = |x: f64| {
                ((x - self.west) / self.dx - 0.5)
                    .ceil()
                    .clamp(0.0, self.cols as f64) as usize
            };
            let (from, to) = (column(left), column(right));
            if from >= to {
                continue;
            }
            let words = from / 64..(to - 1) / 64 + 1;
            for row in first..end.min(rows) {
                let base = row * self.words_per_row;
                if only_open
                    && self.open[base + words.start..base + words.end]
                        .iter()
                        .all(|w| *w == 0)
                {
                    continue;
                }
                let lat = self.row_lat[row];
                self.crossings.clear();
                for ring in polygon {
                    for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                        if (a[1] <= lat) != (b[1] <= lat) {
                            self.crossings.push(interp_crossing(*a, *b, lat));
                        }
                    }
                }
                if self.crossings.len() < 2 {
                    continue;
                }
                self.crossings.sort_unstable_by(f64::total_cmp);
                let mut wrote = false;
                #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
                for pair in self.crossings.chunks_exact(2) {
                    let (from, to) = (column(pair[0]), column(pair[1]));
                    if from < to {
                        set_bits(&mut self.scratch[base..base + self.words_per_row], from, to);
                        wrote = true;
                    }
                }
                if wrote {
                    touched = Some(match touched {
                        Some((lo, hi)) => (lo.min(row), hi.max(row)),
                        None => (row, row),
                    });
                }
            }
        }
        touched
    }
}

/// Compute `[west, south, east, north]` over `points`, returning `None` if `points` is empty or
/// contains any non-finite (`NaN` or `±Inf`) coordinate.
fn finite_bounds<'a>(points: impl IntoIterator<Item = &'a [f64; 2]>) -> Option<[f64; 4]> {
    let mut west = f64::INFINITY;
    let mut south = f64::INFINITY;
    let mut east = f64::NEG_INFINITY;
    let mut north = f64::NEG_INFINITY;
    let mut any = false;
    for &[x, y] in points {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        any = true;
        if x < west {
            west = x;
        }
        if x > east {
            east = x;
        }
        if y < south {
            south = y;
        }
        if y > north {
            north = y;
        }
    }
    any.then_some([west, south, east, north])
}

/// Overflow- and underflow-safe scanline crossing x-coordinate for an edge `(a, b)` straddling `lat`.
fn interp_crossing(mut a: [f64; 2], mut b: [f64; 2], lat: f64) -> f64 {
    if lat == a[1] {
        return a[0];
    }
    if lat == b[1] {
        return b[0];
    }
    // Anchor from the closer endpoint in `y` (breaking exact midpoint ties by lower `y`) to avoid
    // catastrophic cancellation near either end and keep crossing math symmetric in `(a, b)`.
    let da = (lat - a[1]).abs();
    let db = (b[1] - lat).abs();
    let (da, db) = if da.is_finite() && db.is_finite() {
        (da, db)
    } else {
        (
            (0.5 * lat - 0.5 * a[1]).abs(),
            (0.5 * b[1] - 0.5 * lat).abs(),
        )
    };
    if db < da || (db == da && b[1] < a[1]) {
        std::mem::swap(&mut a, &mut b);
    }
    let (lo, hi) = if a[0] <= b[0] {
        (a[0], b[0])
    } else {
        (b[0], a[0])
    };
    let dy = b[1] - a[1];
    let num = lat - a[1];
    let dx = b[0] - a[0];
    let x = if dy.is_finite() && num.is_finite() && dx.is_finite() {
        let prod = num * dx;
        if prod.is_normal() || num == 0.0 || dx == 0.0 {
            a[0] + prod / dy
        } else {
            let t = (num / dy).clamp(0.0, 1.0);
            if t.is_normal() {
                a[0] + t * dx
            } else {
                // Both `num * dx` and `num / dy` hit subnormal/zero; rescale `num` by an exact
                // power of two (`2^54`) to lift subnormal operands without rounding loss.
                const SCALE: f64 = 18014398509481984.0; // 2^54
                let scaled_prod = (num * SCALE) * dx;
                if scaled_prod.is_normal() {
                    a[0] + (scaled_prod / dy) / SCALE
                } else {
                    a[0] + t * dx
                }
            }
        }
    } else {
        let t = if dy.is_finite() {
            if num.is_finite() {
                num / dy
            } else {
                (0.5 * lat - 0.5 * a[1]) / (0.5 * dy)
            }
        } else {
            (0.5 * lat - 0.5 * a[1]) / (0.5 * b[1] - 0.5 * a[1])
        }
        .clamp(0.0, 1.0);
        if dx.is_finite() {
            a[0] + t * dx
        } else {
            2.0 * (0.5 * a[0] + t * (0.5 * b[0] - 0.5 * a[0]))
        }
    };
    x.clamp(lo, hi)
}

/// Set bits `from..to` of a row.
fn set_bits(row: &mut [u64], from: usize, to: usize) {
    let (first, last) = (from / 64, (to - 1) / 64);
    let head = !0u64 << (from % 64);
    let tail = !0u64 >> (63 - (to - 1) % 64);
    if first == last {
        row[first] |= head & tail;
    } else {
        row[first] |= head;
        row[first + 1..last].fill(!0);
        row[last] |= tail;
    }
}

/// One ring that is the box itself: four corners, sides along the axes.
fn is_box(area: &[Polygon], [west, south, east, north]: [f64; 4]) -> bool {
    let [polygon] = area else { return false };
    let [ring] = polygon.as_slice() else {
        return false;
    };
    let closed = ring.len() == 5 && ring.first() == ring.last();
    let corners = if closed { &ring[..4] } else { ring.as_slice() };
    corners.len() == 4
        && corners
            .iter()
            .all(|p| (p[0] == west || p[0] == east) && (p[1] == south || p[1] == north))
        && (0..4).all(|i| (0..i).all(|j| corners[i] != corners[j]))
        && (0..4).all(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            (a[0] == b[0]) != (a[1] == b[1])
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f64, s: f64, e: f64, n: f64) -> Polygon {
        vec![vec![[w, s], [e, s], [e, n], [w, n], [w, s]]]
    }

    #[test]
    fn sample_grid_for_image_picks_largest_odd_factor() {
        let g = SampleGrid::for_image(256, 256, true).unwrap();
        assert_eq!((g.cols, g.rows, g.mercator_rows), (1280, 1280, true));
        let g2 = SampleGrid::for_image(1024, 1024, false).unwrap();
        assert_eq!((g2.cols, g2.rows), (3072, 3072));
        assert!(SampleGrid::for_image(0, 10, false).is_none());
        assert!(SampleGrid::for_image(5000, 10, false).is_none());
    }

    #[test]
    fn sample_coverage_tracks_incremental_box_and_hole_footprints() {
        let area = [rect(0.0, 0.0, 10.0, 10.0)];
        let grid = SampleGrid {
            cols: 10,
            rows: 10,
            mercator_rows: false,
        };
        let mut cov = SampleCoverage::new(&area, grid).unwrap();
        assert_eq!(cov.remaining(), 100);
        assert!(!cov.is_full());

        let g1 = cov.add(&[rect(0.0, 0.0, 5.0, 10.0)]);
        assert_eq!(g1, 50);
        assert_eq!(cov.remaining(), 50);

        // Re-adding the same footprint gains nothing.
        assert_eq!(cov.add(&[rect(0.0, 0.0, 5.0, 10.0)]), 0);

        // Covering the remaining half completes coverage.
        let g2 = cov.add(&[rect(5.0, 0.0, 10.0, 10.0)]);
        assert_eq!(g2, 50);
        assert!(cov.is_full());
    }

    #[test]
    fn rasterize_skips_polygon_with_single_nan_vertex() {
        let grid = SampleGrid {
            cols: 10,
            rows: 10,
            mercator_rows: false,
        };
        let mut cov = SampleCoverage::new(&[rect(0.0, 0.0, 10.0, 10.0)], grid).unwrap();
        // One NaN vertex must not be swallowed by min/max bounds and leak into crossings.
        let bad = vec![vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [f64::NAN, 10.0],
            [0.0, 0.0],
        ]];
        assert_eq!(cov.rasterize(std::slice::from_ref(&bad), true), None);
        assert_eq!(cov.remaining(), 100);
    }

    #[test]
    fn sample_coverage_rejects_non_finite_coordinates() {
        let grid = SampleGrid {
            cols: 10,
            rows: 10,
            mercator_rows: false,
        };
        let valid = rect(0.0, 0.0, 10.0, 10.0);
        let bad_polys = [
            vec![vec![[0.0, 0.0], [10.0, 0.0], [f64::NAN, 10.0], [0.0, 10.0]]],
            vec![vec![
                [0.0, 0.0],
                [10.0, f64::NAN],
                [10.0, 10.0],
                [0.0, 10.0],
            ]],
            vec![vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [f64::INFINITY, 10.0],
                [0.0, 10.0],
            ]],
            vec![vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, f64::NEG_INFINITY],
                [0.0, 10.0],
            ]],
        ];

        for bad in &bad_polys {
            assert!(SampleCoverage::new(std::slice::from_ref(bad), grid).is_none());
            assert!(SampleCoverage::new(&[valid.clone(), bad.clone()], grid).is_none());
        }

        // In `add`, polygons containing non-finite vertices are skipped without corrupting
        // scanline crossings or blocking valid sibling polygons.
        let mut cov = SampleCoverage::new(&[valid], grid).unwrap();
        assert_eq!(cov.remaining(), 100);
        for bad in &bad_polys {
            assert_eq!(cov.add(std::slice::from_ref(bad)), 0);
            assert_eq!(cov.remaining(), 100);
        }

        // Mixed footprint: invalid polygon is skipped while valid half is still rasterized.
        let gained = cov.add(&[bad_polys[0].clone(), rect(0.0, 0.0, 5.0, 10.0)]);
        assert_eq!(gained, 50);
        assert_eq!(cov.remaining(), 50);

        // A polygon with a valid exterior ring and a NaN hole ring is also rejected.
        let bad_hole: Polygon = vec![
            vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0],
            ],
            vec![
                [2.0, 2.0],
                [8.0, f64::NAN],
                [8.0, 8.0],
                [2.0, 8.0],
                [2.0, 2.0],
            ],
        ];
        assert!(SampleCoverage::new(std::slice::from_ref(&bad_hole), grid).is_none());
        assert_eq!(cov.add(&[bad_hole]), 0);
        assert_eq!(cov.remaining(), 50);

        // Degenerate zero-height / zero-width polygons add nothing.
        let flat_h = vec![vec![[0.0, 5.0], [10.0, 5.0], [5.0, 5.0]]];
        let flat_v = vec![vec![[5.0, 0.0], [5.0, 10.0], [5.0, 5.0]]];
        assert_eq!(cov.add(&[flat_h, flat_v]), 0);
        assert_eq!(cov.remaining(), 50);

        // Overflowing constructor spans are rejected cleanly.
        assert!(SampleCoverage::new(&[rect(-1e308, 0.0, 1e308, 10.0)], grid).is_none());
        assert!(SampleCoverage::new(&[rect(0.0, -1e308, 10.0, 1e308)], grid).is_none());
    }

    #[test]
    fn sample_coverage_handles_extreme_finite_interpolation_without_overflow() {
        // Row interpolation with north = 1e308, south = 0.0, rows = 3 must stay finite.
        let huge = SampleGrid {
            cols: 3,
            rows: 3,
            mercator_rows: false,
        };
        let cov = SampleCoverage::new(&[rect(0.0, 0.0, 1e308, 1e308)], huge).unwrap();
        assert_eq!(cov.remaining(), 9);
        assert!(cov.row_lat.iter().all(|lat| lat.is_finite()));

        // Diagonal crossing interpolation at 1e200, ±1e308, and tiny/subnormal-ratio scales
        // must not overflow to Inf/NaN or underflow a representable crossing to 0.
        let x1 = interp_crossing([0.0, 0.0], [1e200, 1e200], 5e199);
        assert!((x1 - 5e199).abs() <= 1e185, "got {x1}");
        let x2 = interp_crossing([-1e308, -1e308], [1e308, 1e308], 0.0);
        assert!(x2.is_finite() && x2.abs() <= 1e293, "got {x2}");
        let x3 = interp_crossing([0.0, 0.0], [1e308, 1e308], 1e-20);
        assert!((x3 - 1e-20).abs() <= 1e-34, "got {x3}");
        let x3_rev = interp_crossing([1e308, 1e308], [0.0, 0.0], 1e-20);
        assert_eq!(x3_rev, x3);
        let x4 = interp_crossing([0.0, 0.0], [1e-200, 1e-200], 5e-201);
        assert!((x4 - 5e-201).abs() <= 1e-215, "got {x4}");
        let x5 = interp_crossing([0.0, 0.0], [3e-162, 3e-162], 1.5e-162);
        assert!((x5 - 1.5e-162).abs() <= 1e-176, "got {x5}");
        let x6 = interp_crossing(
            [0.0, 0.0],
            [2.0_f64.powi(40), 2.0_f64.powi(10)],
            2.0_f64.powi(-1070),
        );
        assert_eq!(x6, 2.0_f64.powi(-1040));
        let x7 = interp_crossing([0.0, 0.0], [1.25, 2.0], f64::from_bits(1));
        assert_eq!(x7, f64::from_bits(1));
        let x8 = interp_crossing([3.595_386_269_724_631e306, 0.01], [f64::MAX, 0.0], 0.0);
        assert_eq!(x8, f64::MAX);
        // Exact midpoint ties must be symmetric regardless of edge orientation.
        assert_eq!(
            interp_crossing([0.1, 0.0], [0.7, 2.0], 1.0),
            interp_crossing([0.7, 2.0], [0.1, 0.0], 1.0)
        );
    }
}
