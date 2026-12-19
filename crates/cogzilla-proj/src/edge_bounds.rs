//! Raster edge-walk bounding-box accumulation: [`EdgeBoundsAcc`] and [`walk_edge_bounds`].
// Adapted from the planar edge walker in pure-proj 0.2, now private.

/// Bounding-box accumulator for sampling raster edges and polylines in a target CRS.
///
/// Tracks the accumulated `[min_x, min_y, max_x, max_y]` extent, whether every sampled
/// point projected to finite coordinates (`all_ok`), and whether consecutive finite samples
/// along any edge jumped by more than `jump_threshold` in `x` (`crosses_seam`, e.g. `180.0`
/// for geographic degrees or `ORIGIN_SHIFT` for Web Mercator metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeBoundsAcc {
    /// Minimum accumulated `x` (`+inf` until a finite point is pushed).
    pub min_x: f64,
    /// Minimum accumulated `y` (`+inf` until a finite point is pushed).
    pub min_y: f64,
    /// Maximum accumulated `x` (`-inf` until a finite point is pushed).
    pub max_x: f64,
    /// Maximum accumulated `y` (`-inf` until a finite point is pushed).
    pub max_y: f64,
    /// `true` while every pushed point was `Some` with finite coordinates.
    pub all_ok: bool,
    /// `true` once consecutive finite edge samples jumped in `x` by more than the jump threshold.
    pub crosses_seam: bool,
    jump_threshold: f64,
}

impl EdgeBoundsAcc {
    /// Create an empty accumulator. `jump_threshold` is the `x` distance (in target CRS units)
    /// between consecutive edge samples above which `crosses_seam` is set.
    #[inline]
    pub fn new(jump_threshold: f64) -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            all_ok: true,
            crosses_seam: false,
            jump_threshold,
        }
    }

    /// Returns `true` when all four accumulated bounds are finite (at least one finite point was pushed).
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

    /// Accumulated bounds as `[min_x, min_y, max_x, max_y]` in target CRS units.
    #[inline]
    pub fn bounds(&self) -> [f64; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y]
    }

    /// Accumulate a single projected point without seam-jump tracking.
    #[inline]
    pub fn push_point(&mut self, pt: Option<(f64, f64)>) {
        if let Some((x, y)) = pt
            && x.is_finite()
            && y.is_finite()
        {
            self.min_x = self.min_x.min(x);
            self.max_x = self.max_x.max(x);
            self.min_y = self.min_y.min(y);
            self.max_y = self.max_y.max(y);
        } else {
            self.all_ok = false;
        }
    }

    /// Walk a sequence of `(col, row)` points, resetting seam-jump tracking at the start of the
    /// sequence and flagging `crosses_seam` whenever consecutive finite `x` samples jump by more
    /// than `jump_threshold`.
    #[inline]
    pub fn walk_polyline<I, F>(&mut self, pts: I, mut project: F)
    where
        I: IntoIterator<Item = (f64, f64)>,
        F: FnMut(f64, f64) -> Option<(f64, f64)>,
    {
        let mut prev_x: Option<f64> = None;
        for (col, row) in pts {
            if let Some((x, y)) = project(col, row)
                && x.is_finite()
                && y.is_finite()
            {
                if let Some(px) = prev_x
                    && (x - px).abs() > self.jump_threshold
                {
                    self.crosses_seam = true;
                }
                prev_x = Some(x);
                self.min_x = self.min_x.min(x);
                self.max_x = self.max_x.max(x);
                self.min_y = self.min_y.min(y);
                self.max_y = self.max_y.max(y);
            } else {
                self.all_ok = false;
            }
        }
    }

    /// Walk all four edges of `[0..width] × [0..height]` with `steps` segments per edge
    /// (clamped to at least 1 segment so all four corners are always sampled).
    pub fn walk_edges<F>(&mut self, width: f64, height: f64, steps: usize, mut project: F)
    where
        F: FnMut(f64, f64) -> Option<(f64, f64)>,
    {
        let steps = steps.max(1);
        let denom = steps as f64;
        for edge in 0..4 {
            self.walk_polyline(
                (0..=steps).map(|i| {
                    let t = (i as f64) / denom;
                    match edge {
                        0 => (t * width, 0.0),
                        1 => (t * width, height),
                        2 => (0.0, t * height),
                        _ => (width, t * height),
                    }
                }),
                &mut project,
            );
        }
    }
}

/// Walk all four edges of a `[0..width] × [0..height]` raster with `steps` segments per edge,
/// projecting each sample via `project` and flagging `x` jumps exceeding `jump_threshold`.
pub fn walk_edge_bounds<F>(
    width: f64,
    height: f64,
    steps: usize,
    jump_threshold: f64,
    project: F,
) -> EdgeBoundsAcc
where
    F: FnMut(f64, f64) -> Option<(f64, f64)>,
{
    let mut acc = EdgeBoundsAcc::new(jump_threshold);
    acc.walk_edges(width, height, steps, project);
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    // -------------------------------------------------------------------------
    // EdgeBoundsAcc
    // -------------------------------------------------------------------------

    #[test]
    fn edge_bounds_acc_empty_initial_state() {
        let acc = EdgeBoundsAcc::new(180.0);
        assert!(!acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert_eq!(
            acc.bounds(),
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ]
        );
    }

    #[test]
    fn edge_bounds_acc_single_point() {
        let mut acc = EdgeBoundsAcc::new(180.0);
        acc.push_point(Some((3.5, -7.25)));
        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert_eq!(acc.bounds(), [3.5, -7.25, 3.5, -7.25]);
    }

    #[test]
    fn edge_bounds_acc_normal_accumulation_negative_and_positive() {
        let mut acc = EdgeBoundsAcc::new(10.0);
        // Large x jumps via push_point do not trigger seam-jump tracking.
        acc.push_point(Some((-120.5, 35.0)));
        acc.push_point(Some((140.25, -45.5)));
        acc.push_point(Some((0.0, 0.0)));
        acc.push_point(Some((-10.0, 89.0)));

        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert_eq!(acc.bounds(), [-120.5, -45.5, 140.25, 89.0]);
    }

    #[test]
    fn edge_bounds_acc_rejects_none_nan_and_infinite() {
        // Only invalid points: remains invalid and marks all_ok = false.
        let mut only_bad = EdgeBoundsAcc::new(180.0);
        only_bad.push_point(None);
        only_bad.push_point(Some((f64::NAN, 1.0)));
        only_bad.push_point(Some((1.0, f64::NAN)));
        only_bad.push_point(Some((f64::INFINITY, 1.0)));
        only_bad.push_point(Some((1.0, f64::NEG_INFINITY)));
        only_bad.push_point(Some((f64::NEG_INFINITY, f64::INFINITY)));
        assert!(!only_bad.is_valid());
        assert!(!only_bad.all_ok);
        assert!(!only_bad.crosses_seam);

        // Mixed valid and invalid points: valid bounds are preserved, all_ok = false.
        let mut mixed = EdgeBoundsAcc::new(180.0);
        mixed.push_point(Some((-5.0, 2.0)));
        mixed.push_point(Some((f64::NAN, 100.0)));
        mixed.push_point(Some((f64::INFINITY, -100.0)));
        mixed.push_point(None);
        mixed.push_point(Some((10.0, -3.0)));
        assert!(mixed.is_valid());
        assert!(!mixed.all_ok);
        assert_eq!(mixed.bounds(), [-5.0, -3.0, 10.0, 2.0]);
    }

    #[test]
    fn edge_bounds_acc_walk_polyline_seam_detection_and_reset() {
        // Empty polyline leaves state untouched.
        let mut empty = EdgeBoundsAcc::new(180.0);
        empty.walk_polyline(std::iter::empty(), |x, y| Some((x, y)));
        assert!(!empty.is_valid());
        assert!(empty.all_ok);
        assert!(!empty.crosses_seam);

        // Exact jump == jump_threshold does NOT flag crosses_seam (strict `>`).
        let mut exact = EdgeBoundsAcc::new(180.0);
        exact.walk_polyline([(0.0, 0.0), (180.0, 10.0)], |x, y| Some((x, y)));
        assert!(exact.is_valid());
        assert!(exact.all_ok);
        assert!(!exact.crosses_seam);
        assert_eq!(exact.bounds(), [0.0, 0.0, 180.0, 10.0]);

        // Jump strictly greater than jump_threshold flags crosses_seam.
        let mut crossed = EdgeBoundsAcc::new(180.0);
        crossed.walk_polyline([(179.0, 10.0), (-179.0, 10.0)], |x, y| Some((x, y)));
        assert!(crossed.is_valid());
        assert!(crossed.all_ok);
        assert!(crossed.crosses_seam);
        assert_eq!(crossed.bounds(), [-179.0, 10.0, 179.0, 10.0]);

        // Separate walk_polyline calls reset prev_x, so a jump across polylines
        // does NOT flag crosses_seam.
        let mut separate = EdgeBoundsAcc::new(180.0);
        separate.walk_polyline([(170.0, 0.0), (179.0, 0.0)], |x, y| Some((x, y)));
        separate.walk_polyline([(-179.0, 5.0), (-170.0, 5.0)], |x, y| Some((x, y)));
        assert!(separate.is_valid());
        assert!(separate.all_ok);
        assert!(!separate.crosses_seam);
        assert_eq!(separate.bounds(), [-179.0, 0.0, 179.0, 5.0]);

        // A failed/non-finite point mid-polyline marks all_ok = false without
        // clearing prev_x, so a seam jump across the gap is still detected.
        let mut gapped = EdgeBoundsAcc::new(180.0);
        gapped.walk_polyline([(179.0, 0.0), (0.0, 0.0), (-179.0, 1.0)], |x, y| {
            if x == 0.0 { None } else { Some((x, y)) }
        });
        assert!(gapped.is_valid());
        assert!(!gapped.all_ok);
        assert!(gapped.crosses_seam);
        assert_eq!(gapped.bounds(), [-179.0, 0.0, 179.0, 1.0]);
    }

    // -------------------------------------------------------------------------
    // walk_edge_bounds / walk_edges
    // -------------------------------------------------------------------------

    #[test]
    fn walk_edge_bounds_samples_corners_and_curved_interior_edges() {
        let width = 100.0;
        let height = 50.0;
        let steps = 16;
        let mut sample_count = 0usize;

        // Simulate a bowed projection where the midpoints of top/bottom edges
        // bulge outward in y and left/right edges bulge outward in x.
        let acc = walk_edge_bounds(width, height, steps, 1000.0, |c, r| {
            sample_count += 1;
            let u = c / width;
            let v = r / height;
            let x_bulge = 10.0 * (4.0 * v * (1.0 - v)); // peaks at +10 when v = 0.5
            let y_bulge = 5.0 * (4.0 * u * (1.0 - u)); // peaks at +5 when u = 0.5
            let x = c + if c == width { x_bulge } else { -x_bulge };
            let y = r + if r == height { y_bulge } else { -y_bulge };
            Some((x, y))
        });

        assert_eq!(sample_count, 4 * (steps + 1));
        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert!((acc.min_x - (-10.0)).abs() < 1e-12);
        assert!((acc.max_x - 110.0).abs() < 1e-12);
        assert!((acc.min_y - (-5.0)).abs() < 1e-12);
        assert!((acc.max_y - 55.0).abs() < 1e-12);

        // With steps = 1, only the four corners are sampled (bulge is 0 at corners).
        let corners_only = walk_edge_bounds(width, height, 1, 1000.0, |c, r| Some((c, r)));
        assert!(corners_only.is_valid());
        assert!(corners_only.all_ok);
        assert_eq!(corners_only.bounds(), [0.0, 0.0, width, height]);
    }

    #[test]
    fn walk_edge_bounds_steps_zero_clamps_to_one_and_visits_all_corners() {
        let mut visited = Vec::new();
        let acc = walk_edge_bounds(100.0, 50.0, 0, 1000.0, |c, r| {
            visited.push((c, r));
            Some((c, r))
        });
        assert_eq!(visited.len(), 8);
        assert!(visited.contains(&(0.0, 0.0)));
        assert!(visited.contains(&(100.0, 0.0)));
        assert!(visited.contains(&(0.0, 50.0)));
        assert!(visited.contains(&(100.0, 50.0)));
        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert_eq!(acc.bounds(), [0.0, 0.0, 100.0, 50.0]);

        // Regression: with a non-axis-aligned / sheared projection, omitting the
        // `(width, height)` corner when `steps == 0` previously underestimated `max_x`.
        let sheared = walk_edge_bounds(1.0, 1.0, 0, 1000.0, |x, y| Some((x + y, y)));
        assert!(sheared.is_valid());
        assert!(sheared.all_ok);
        assert!(!sheared.crosses_seam);
        assert_eq!(sheared.bounds(), [0.0, 0.0, 2.0, 1.0]);
    }

    #[test]
    fn walk_edge_bounds_antimeridian_seam_crossing() {
        // Raster spanning 175°..185° wrapped into [-180°, 180°].
        let acc = walk_edge_bounds(100.0, 100.0, 10, 180.0, |c, r| {
            let mut lon = 175.0 + (c / 100.0) * 10.0;
            if lon > 180.0 {
                lon -= 360.0;
            }
            let lat = -10.0 + (r / 100.0) * 20.0;
            Some((lon, lat))
        });

        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(acc.crosses_seam);
        assert_eq!(acc.min_y, -10.0);
        assert_eq!(acc.max_y, 10.0);
    }

    #[test]
    fn walk_edge_bounds_partial_and_total_non_finite_fallbacks() {
        // Partial failures (e.g. polar / out-of-domain corners return None or NaN).
        let partial = walk_edge_bounds(100.0, 100.0, 4, 1000.0, |c, r| {
            if c == 0.0 && r == 0.0 {
                None
            } else if c == 100.0 && r == 100.0 {
                Some((f64::NAN, r))
            } else if c == 100.0 && r == 0.0 {
                Some((c, f64::INFINITY))
            } else {
                Some((c, r))
            }
        });
        assert!(partial.is_valid());
        assert!(!partial.all_ok);
        assert!(!partial.crosses_seam);
        assert_eq!(partial.bounds(), [0.0, 0.0, 100.0, 100.0]);

        // Total failure: every edge sample returns None or non-finite.
        let total = walk_edge_bounds(100.0, 100.0, 4, 1000.0, |c, _| {
            if c < 50.0 {
                None
            } else {
                Some((f64::INFINITY, f64::NAN))
            }
        });
        assert!(!total.is_valid());
        assert!(!total.all_ok);
    }

    #[test]
    fn walk_edge_bounds_degenerate_zero_width_and_height() {
        let zero_w = walk_edge_bounds(0.0, 80.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
        assert!(zero_w.is_valid());
        assert!(zero_w.all_ok);
        assert_eq!(zero_w.bounds(), [5.0, -10.0, 5.0, 70.0]);

        let zero_h = walk_edge_bounds(80.0, 0.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
        assert!(zero_h.is_valid());
        assert!(zero_h.all_ok);
        assert_eq!(zero_h.bounds(), [5.0, -10.0, 85.0, -10.0]);

        let zero_both = walk_edge_bounds(0.0, 0.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
        assert!(zero_both.is_valid());
        assert!(zero_both.all_ok);
        assert_eq!(zero_both.bounds(), [5.0, -10.0, 5.0, -10.0]);
    }
}
