//! TMS zoom-level and raster edge-bounds helpers shared by `crs` and `rpc`.

pub(crate) const CELL0_MERC: f64 = 156_543.033_928_040_97;
pub(crate) const MAX_Z_MERC: u8 = 24;
pub(crate) const CELL0_CRS84: f64 = 180.0 / 256.0;
pub(crate) const MAX_Z_CRS84: u8 = 23;

/// Bounding-box accumulator for sampling raster edges and polylines in a target CRS.
///
/// Tracks the accumulated `[min_x, min_y, max_x, max_y]` extent, whether every sampled
/// point projected to finite coordinates (`all_ok`), and whether consecutive finite samples
/// along any edge jumped by more than `jump_threshold` in `x` (`crosses_seam`, e.g. `180.0`
/// for geographic degrees or `ORIGIN_SHIFT` for Web Mercator metres).
#[derive(Debug, Clone, Copy)]
pub struct EdgeBoundsAcc {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub all_ok: bool,
    pub crosses_seam: bool,
    jump_threshold: f64,
}

impl EdgeBoundsAcc {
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

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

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

    /// Walk all four edges of `[0..width] × [0..height]` with `steps` segments per edge.
    pub fn walk_edges<F>(&mut self, width: f64, height: f64, steps: usize, mut project: F)
    where
        F: FnMut(f64, f64) -> Option<(f64, f64)>,
    {
        let denom = steps.max(1) as f64;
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

/// Compute `(res, warp_w, warp_h)` from an edge-walk accumulator and diagonal corners `(ul, lr)`.
/// Returns `None` if edge sampling failed, crossed a seam, or produced a degenerate diagonal.
#[inline]
pub(crate) fn warped_diagonal_res(
    acc: &EdgeBoundsAcc,
    ul: Option<(f64, f64)>,
    lr: Option<(f64, f64)>,
    wf: f64,
    hf: f64,
    half_world: f64,
    min_diag: f64,
) -> Option<(f64, f64, f64)> {
    if !acc.all_ok || acc.crosses_seam {
        return None;
    }
    let ((ux, uy), (lx, ly)) = (ul?, lr?);
    let diag = (lx - ux).hypot(ly - uy);
    if (lx - ux).abs() >= half_world || diag <= min_diag {
        return None;
    }
    let res = diag / wf.hypot(hf);
    let ww = ((acc.max_x - acc.min_x) / res + 0.5).floor().max(1.0);
    let wh = ((acc.max_y - acc.min_y) / res + 0.5).floor().max(1.0);
    Some((res, ww, wh))
}

/// Compute `(minzoom, maxzoom)` from a target resolution and warped dimensions.
#[inline]
pub(crate) fn zoom_range_from_res(
    res: f64,
    warp_w: f64,
    warp_h: f64,
    cell0: f64,
    max_z: u8,
) -> (u8, u8) {
    let ov_level = max_overview_level(warp_w, warp_h, 256.0);
    let maxzoom = zoom_for_res(res, cell0, max_z);
    let minzoom = zoom_for_res(res * f64::from(1u32 << ov_level), cell0, max_z).min(maxzoom);
    (minzoom, maxzoom)
}

/// Maximum virtual overview level whose smallest dimension stays above `minsize` pixels,
/// matching `rio_tiler.io.base.get_maximum_overview_level`.
#[inline]
pub(crate) fn max_overview_level(width: f64, height: f64, minsize: f64) -> u32 {
    let mut level = 0u32;
    while level < 30 && (width.min(height) / f64::from(1u32 << level)).floor() > minsize {
        level += 1;
    }
    level
}

/// Closest TMS zoom level for a target pixel resolution `res` in TMS units, matching
/// GDAL's COG driver and `morecantile.TileMatrixSet.zoom_for_res(..., zoom_level_strategy="auto")`.
#[inline]
pub(crate) fn zoom_for_res(res: f64, cell0: f64, max_z: u8) -> u8 {
    if !res.is_finite() || res <= 0.0 {
        return max_z;
    }
    let cell = |z: u8| cell0 / (1u64 << z) as f64;
    let mut zoom = 0u8;
    for z in 0..=max_z {
        zoom = z;
        let cz = cell(z);
        if res > cz || (res - cz).abs() / cz <= 1e-8 {
            break;
        }
    }
    let cz = cell(zoom);
    if zoom > 0 && (res - cz).abs() / cz > 1e-8 && (cell(zoom - 1) / res) < (res / cz) {
        zoom -= 1;
    }
    zoom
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
            if x == 0.0 {
                None
            } else {
                Some((x, y))
            }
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
    fn walk_edge_bounds_steps_zero_avoids_division_by_zero() {
        let mut visited = Vec::new();
        let acc = walk_edge_bounds(100.0, 50.0, 0, 1000.0, |c, r| {
            visited.push((c, r));
            Some((c, r))
        });
        assert_eq!(visited.len(), 4);
        assert!(acc.is_valid());
        assert!(acc.all_ok);
        assert!(!acc.crosses_seam);
        assert_eq!(acc.bounds(), [0.0, 0.0, 100.0, 50.0]);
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

    // -------------------------------------------------------------------------
    // warped_diagonal_res
    // -------------------------------------------------------------------------

    #[test]
    fn warped_diagonal_res_normal_web_mercator_and_wgs84() {
        // Web Mercator: 1000 x 500 px at 10 m/px.
        let wf = 1000.0;
        let hf = 500.0;
        let acc = walk_edge_bounds(wf, hf, 4, 20_037_508.342_789_244, |c, r| {
            Some((100_000.0 + c * 10.0, 500_000.0 - r * 10.0))
        });
        let (res, ww, wh) = warped_diagonal_res(
            &acc,
            Some((100_000.0, 500_000.0)),
            Some((110_000.0, 495_000.0)),
            wf,
            hf,
            20_037_508.342_789_244,
            1e-9,
        )
        .expect("valid mercator diagonal");
        assert!((res - 10.0).abs() < 1e-12);
        assert_eq!(ww, 1000.0);
        assert_eq!(wh, 500.0);

        // WGS84: 360 x 180 px at 0.01 deg/px.
        let acc_geo = walk_edge_bounds(360.0, 180.0, 4, 180.0, |c, r| {
            Some((-120.0 + c * 0.01, 40.0 - r * 0.01))
        });
        let (res_g, ww_g, wh_g) = warped_diagonal_res(
            &acc_geo,
            Some((-120.0, 40.0)),
            Some((-116.4, 38.2)),
            360.0,
            180.0,
            180.0,
            1e-9,
        )
        .expect("valid WGS84 diagonal");
        assert!((res_g - 0.01).abs() < 1e-12);
        assert_eq!(ww_g, 360.0);
        assert_eq!(wh_g, 180.0);
    }

    #[test]
    fn warped_diagonal_res_rejects_failed_seam_missing_and_guards() {
        let mut ok_acc = EdgeBoundsAcc::new(180.0);
        ok_acc.push_point(Some((0.0, 0.0)));
        ok_acc.push_point(Some((10.0, 10.0)));

        // Missing corners -> None.
        assert!(warped_diagonal_res(&ok_acc, None, Some((10.0, 10.0)), 10.0, 10.0, 180.0, 1e-9).is_none());
        assert!(warped_diagonal_res(&ok_acc, Some((0.0, 0.0)), None, 10.0, 10.0, 180.0, 1e-9).is_none());

        // !acc.all_ok -> None.
        let mut bad_acc = ok_acc;
        bad_acc.push_point(None);
        assert!(warped_diagonal_res(
            &bad_acc,
            Some((0.0, 0.0)),
            Some((10.0, 10.0)),
            10.0,
            10.0,
            180.0,
            1e-9
        )
        .is_none());

        // acc.crosses_seam -> None.
        let mut seam_acc = ok_acc;
        seam_acc.crosses_seam = true;
        assert!(warped_diagonal_res(
            &seam_acc,
            Some((0.0, 0.0)),
            Some((10.0, 10.0)),
            10.0,
            10.0,
            180.0,
            1e-9
        )
        .is_none());

        // (lx - ux).abs() >= half_world -> None (exact and strictly greater).
        assert!(warped_diagonal_res(
            &ok_acc,
            Some((-90.0, 0.0)),
            Some((90.0, 10.0)),
            10.0,
            10.0,
            180.0,
            1e-9
        )
        .is_none());
        assert!(warped_diagonal_res(
            &ok_acc,
            Some((-100.0, 0.0)),
            Some((100.0, 10.0)),
            10.0,
            10.0,
            180.0,
            1e-9
        )
        .is_none());

        // diag <= min_diag -> None (zero diagonal and exact equality).
        assert!(warped_diagonal_res(
            &ok_acc,
            Some((5.0, 5.0)),
            Some((5.0, 5.0)),
            10.0,
            10.0,
            180.0,
            1e-9
        )
        .is_none());
        assert!(warped_diagonal_res(
            &ok_acc,
            Some((0.0, 0.0)),
            Some((3.0, 4.0)),
            10.0,
            10.0,
            180.0,
            5.0
        )
        .is_none());
    }

    #[test]
    fn warped_diagonal_res_clamps_warped_dimensions_to_at_least_one() {
        let mut single = EdgeBoundsAcc::new(180.0);
        single.push_point(Some((1.0, 2.0)));

        let (res, ww, wh) = warped_diagonal_res(
            &single,
            Some((0.0, 0.0)),
            Some((3.0, 4.0)),
            3.0,
            4.0,
            180.0,
            1e-9,
        )
        .expect("valid diagonal with degenerate zero-extent acc");
        assert!((res - 1.0).abs() < 1e-12);
        assert_eq!(ww, 1.0);
        assert_eq!(wh, 1.0);
    }

    // -------------------------------------------------------------------------
    // max_overview_level
    // -------------------------------------------------------------------------

    #[test]
    fn max_overview_level_boundaries_and_asymmetry() {
        // Zero, negative, or <= minsize -> 0.
        assert_eq!(max_overview_level(0.0, 0.0, 256.0), 0);
        assert_eq!(max_overview_level(-100.0, 1000.0, 256.0), 0);
        assert_eq!(max_overview_level(256.0, 256.0, 256.0), 0);

        // Exact power-of-two transitions around minsize = 256.
        assert_eq!(max_overview_level(257.0, 257.0, 256.0), 1);
        assert_eq!(max_overview_level(512.0, 512.0, 256.0), 1);
        assert_eq!(max_overview_level(513.0, 513.0, 256.0), 1); // floor(513 / 2) == 256
        assert_eq!(max_overview_level(514.0, 514.0, 256.0), 2); // floor(514 / 2) == 257 > 256
        assert_eq!(max_overview_level(1024.0, 1024.0, 256.0), 2);
        assert_eq!(max_overview_level(1027.0, 1027.0, 256.0), 2); // floor(1027 / 4) == 256
        assert_eq!(max_overview_level(1028.0, 1028.0, 256.0), 3); // floor(1028 / 4) == 257 > 256

        // Governed by the smaller dimension.
        assert_eq!(max_overview_level(256.0, 100_000.0, 256.0), 0);
        assert_eq!(max_overview_level(100_000.0, 512.0, 256.0), 1);
        assert_eq!(max_overview_level(2048.0, 1024.0, 256.0), 2);

        // Hard cap at 30 for huge/infinite dimensions.
        assert_eq!(max_overview_level(1e15, 1e15, 256.0), 30);
        assert_eq!(max_overview_level(f64::INFINITY, f64::INFINITY, 256.0), 30);
    }

    // -------------------------------------------------------------------------
    // zoom_for_res
    // -------------------------------------------------------------------------

    #[test]
    fn zoom_for_res_exact_levels_web_mercator_and_wgs84() {
        for z in 0..=MAX_Z_MERC {
            let res = CELL0_MERC / (1u64 << z) as f64;
            assert_eq!(
                zoom_for_res(res, CELL0_MERC, MAX_Z_MERC),
                z,
                "WebMercator exact zoom {z}"
            );
        }

        for z in 0..=MAX_Z_CRS84 {
            let res = CELL0_CRS84 / (1u64 << z) as f64;
            assert_eq!(
                zoom_for_res(res, CELL0_CRS84, MAX_Z_CRS84),
                z,
                "WGS84/CRS84 exact zoom {z}"
            );
        }
    }

    #[test]
    fn zoom_for_res_degenerate_non_positive_and_non_finite_returns_max_z() {
        for bad in [
            0.0,
            -0.0,
            -1.0,
            -1e-12,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(zoom_for_res(bad, CELL0_MERC, MAX_Z_MERC), MAX_Z_MERC);
            assert_eq!(zoom_for_res(bad, CELL0_CRS84, MAX_Z_CRS84), MAX_Z_CRS84);
        }
    }

    #[test]
    fn zoom_for_res_clamps_to_min_and_max_zoom() {
        // Coarser than z=0 clamps to 0.
        assert_eq!(zoom_for_res(CELL0_MERC * 1.5, CELL0_MERC, MAX_Z_MERC), 0);
        assert_eq!(zoom_for_res(CELL0_MERC * 1000.0, CELL0_MERC, MAX_Z_MERC), 0);
        assert_eq!(zoom_for_res(CELL0_CRS84 * 4.0, CELL0_CRS84, MAX_Z_CRS84), 0);

        // Finer than max_z clamps to max_z.
        let finest_merc = CELL0_MERC / (1u64 << MAX_Z_MERC) as f64;
        assert_eq!(
            zoom_for_res(finest_merc / 10.0, CELL0_MERC, MAX_Z_MERC),
            MAX_Z_MERC
        );
        assert_eq!(zoom_for_res(1e-12, CELL0_MERC, MAX_Z_MERC), MAX_Z_MERC);

        let finest_geo = CELL0_CRS84 / (1u64 << MAX_Z_CRS84) as f64;
        assert_eq!(
            zoom_for_res(finest_geo / 10.0, CELL0_CRS84, MAX_Z_CRS84),
            MAX_Z_CRS84
        );

        // max_z == 0 always returns 0.
        assert_eq!(zoom_for_res(1e-6, CELL0_MERC, 0), 0);
        assert_eq!(zoom_for_res(CELL0_MERC * 2.0, CELL0_MERC, 0), 0);
        assert_eq!(zoom_for_res(0.0, CELL0_MERC, 0), 0);
    }

    #[test]
    fn zoom_for_res_tolerance_and_geometric_midpoint() {
        // Relative tolerance of 1e-8 snaps slightly-below-cell(z) to z.
        let z = 10u8;
        let cz = CELL0_MERC / (1u64 << z) as f64;
        assert_eq!(zoom_for_res(cz * (1.0 - 5e-9), CELL0_MERC, MAX_Z_MERC), z);

        // Between z-1 and z, the decision boundary is the geometric mean
        // sqrt(cell(z-1) * cell(z)) = cell(z) * sqrt(2).
        let geo_mid = cz * std::f64::consts::SQRT_2;
        assert_eq!(zoom_for_res(geo_mid * 1.001, CELL0_MERC, MAX_Z_MERC), z - 1);
        assert_eq!(zoom_for_res(geo_mid * 0.999, CELL0_MERC, MAX_Z_MERC), z);

        // Same geometric-mean behavior for WGS84/CRS84.
        let cz_geo = CELL0_CRS84 / (1u64 << 8) as f64;
        let mid_geo = cz_geo * std::f64::consts::SQRT_2;
        assert_eq!(zoom_for_res(mid_geo * 1.001, CELL0_CRS84, MAX_Z_CRS84), 7);
        assert_eq!(zoom_for_res(mid_geo * 0.999, CELL0_CRS84, MAX_Z_CRS84), 8);
    }

    // -------------------------------------------------------------------------
    // zoom_range_from_res
    // -------------------------------------------------------------------------

    #[test]
    fn zoom_range_from_res_web_mercator_and_wgs84() {
        // Small raster (<= 256 px): ov_level == 0 -> minzoom == maxzoom.
        let res_z14 = CELL0_MERC / (1u64 << 14) as f64;
        assert_eq!(
            zoom_range_from_res(res_z14, 256.0, 256.0, CELL0_MERC, MAX_Z_MERC),
            (14, 14)
        );

        // 1024 x 1024 raster: ov_level == 2 -> minzoom = 12, maxzoom = 14.
        assert_eq!(
            zoom_range_from_res(res_z14, 1024.0, 1024.0, CELL0_MERC, MAX_Z_MERC),
            (12, 14)
        );

        // Asymmetric WGS84 raster: 2048 x 1024 -> min dim 1024 -> ov_level == 2.
        let res_geo_z10 = CELL0_CRS84 / (1u64 << 10) as f64;
        assert_eq!(
            zoom_range_from_res(res_geo_z10, 2048.0, 1024.0, CELL0_CRS84, MAX_Z_CRS84),
            (8, 10)
        );
    }

    #[test]
    fn zoom_range_from_res_clamps_and_handles_degenerate_inputs() {
        // Large overview count at low zoom clamps minzoom to 0.
        let res_z1 = CELL0_MERC / 2.0;
        assert_eq!(
            zoom_range_from_res(res_z1, 4096.0, 4096.0, CELL0_MERC, MAX_Z_MERC),
            (0, 1)
        );

        // Ultra-fine resolution clamps maxzoom to max_z while overviews step down
        // from the actual resolution, still preserving minzoom <= maxzoom.
        let (min_z, max_z) =
            zoom_range_from_res(1e-9, 1024.0, 1024.0, CELL0_MERC, MAX_Z_MERC);
        assert_eq!(max_z, MAX_Z_MERC);
        assert!(min_z <= max_z);

        // Degenerate resolutions (0, negative, NaN) clamp both to max_z.
        for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                zoom_range_from_res(bad, 1024.0, 1024.0, CELL0_MERC, MAX_Z_MERC),
                (MAX_Z_MERC, MAX_Z_MERC)
            );
        }

        // Invariant: minzoom <= maxzoom <= max_z across a sweep of sizes & resolutions.
        for &(cell0, max_limit) in &[(CELL0_MERC, MAX_Z_MERC), (CELL0_CRS84, MAX_Z_CRS84)] {
            for &dim in &[1.0, 128.0, 256.0, 512.0, 4096.0, 65536.0] {
                for z in 0..=max_limit {
                    let res = cell0 / (1u64 << z) as f64;
                    let (mn, mx) = zoom_range_from_res(res, dim, dim, cell0, max_limit);
                    assert!(mn <= mx && mx <= max_limit);
                }
            }
        }
    }
}
