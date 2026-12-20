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
}
