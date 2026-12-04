//! Consuming mosaic reduction state machine (SM-3: `OpenFold<T>` -> `ClosedFold<T>`).
//!
//! Enforces by construction that once a pixel-selection reduction reaches completion (e.g.
//! `Selection::First` hits 100% pixel coverage), no further scenes can be pushed into the fold,
//! and tracks the promoted output [`SampleType`] associatively via [`DtypeRule`].

use cogzilla_kernel::pixel_selection::{Fold, Sample};
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
use cogzilla_kernel::pixel_selection::Selection;
#[cfg(test)]
use cogzilla_kernel::pixel_selection::Selected;
use cogzilla_raster::SampleType;

use crate::array_type::DtypeRule;

/// Initial read-ahead concurrency window for a mosaic [`Selection`].
///
/// - Large windows (`allow_eager == false`) always start at `1` to keep memory and I/O bounded.
/// - Small tiles (`allow_eager == true`) with [`Selection::First`] start at `2` (capped by
///   `max_ahead`) — keeping both 1-scene tiles and 2-scene swath seams at 1 RTT while cutting
///   read amplification 4× vs. eager 8 on full-coverage tiles, then ramping `2 -> 4 -> 8` via
///   [`ramp_mosaic_ahead`] if still incomplete.
/// - Reducers that require every scene open up to `max_ahead` eagerly on small tiles.
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
#[inline]
pub(crate) const fn initial_mosaic_ahead(
    selection: Selection,
    allow_eager: bool,
    max_ahead: usize,
) -> usize {
    if !allow_eager || max_ahead == 0 {
        1
    } else if matches!(selection, Selection::First) {
        if max_ahead < 2 { max_ahead } else { 2 }
    } else {
        max_ahead
    }
}

/// Exponentially ramp the read-ahead window after an incomplete scene, capped at `max_ahead`.
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
#[inline]
pub(crate) const fn ramp_mosaic_ahead(current: usize, max_ahead: usize) -> usize {
    let doubled = current.saturating_mul(2);
    if doubled > max_ahead {
        max_ahead
    } else if doubled == 0 {
        1
    } else {
        doubled
    }
}

/// Consuming transition result from [`OpenFold::push_scene`].
pub(crate) enum FoldStep<T: Sample> {
    /// More scenes may still contribute pixels.
    Continue(OpenFold<T>),
    /// Reduction is complete (`Fold::is_done()` is true); no further scenes may be pushed.
    Done(ClosedFold<T>),
}

/// Open mosaic pixel-selection fold accepting scenes in catalog order.
pub(crate) struct OpenFold<T: Sample> {
    fold: Fold<T>,
    first_st: SampleType,
    dtype_rule: DtypeRule,
}

/// Finalized mosaic fold that can only be consumed to produce a [`Selected<T>`].
pub(crate) struct ClosedFold<T: Sample> {
    fold: Fold<T>,
    first_st: SampleType,
    widest_st: SampleType,
}

impl<T: Sample> OpenFold<T> {
    /// Wrap a newly constructed [`Fold<T>`] seeded with the first scene's [`SampleType`] and
    /// uncollapsed [`DtypeRule`] bitset.
    #[inline]
    pub(crate) fn new(fold: Fold<T>, first_st: SampleType, dtype_rule: DtypeRule) -> Self {
        let mut rule = DtypeRule::of(first_st);
        rule = rule.merge(dtype_rule);
        Self {
            fold,
            first_st,
            dtype_rule: rule,
        }
    }

    /// Expected band count for incoming scenes.
    #[inline]
    pub(crate) fn bands(&self) -> usize {
        self.fold.bands()
    }

    /// Expected raw input band count for `quality_expr` scoring (`bands()` for non-scored folds).
    #[inline]
    pub(crate) fn score_bands(&self) -> usize {
        self.fold.score_bands()
    }

    /// Push one scene's band-major samples, uncollapsed [`DtypeRule`] bitset, and integer-source
    /// flag into the fold, consuming `self` and transitioning to [`FoldStep::Done`] as soon as
    /// the reduction reaches completion.
    pub(crate) fn push_scene(
        mut self,
        samples: impl Iterator<Item = T>,
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold.add(samples, integer);
        if self.fold.is_done() {
            FoldStep::Done(self.close())
        } else {
            FoldStep::Continue(self)
        }
    }

    /// Push one scene's post-expression samples together with its pre-expression `score_planes`
    /// (`score_bands * pixels`, band-major), uncollapsed [`DtypeRule`] bitset, and integer-source
    /// flag.
    pub(crate) fn push_scene_with_score_planes(
        mut self,
        samples: impl Iterator<Item = T>,
        score_planes: &[T],
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold.add_with_score_planes(samples, score_planes, integer);
        if self.fold.is_done() {
            FoldStep::Done(self.close())
        } else {
            FoldStep::Continue(self)
        }
    }

    /// Push one scene's post-expression samples together with separate per-band pre-expression
    /// `score_planes` slices (avoiding flattening), uncollapsed [`DtypeRule`] bitset, and
    /// integer-source flag.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn push_scene_with_score_slices<P: AsRef<[T]>>(
        mut self,
        samples: impl Iterator<Item = T>,
        score_planes: &[P],
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold.add_with_score_slices(samples, score_planes, integer);
        if self.fold.is_done() {
            FoldStep::Done(self.close())
        } else {
            FoldStep::Continue(self)
        }
    }

    /// Close the fold when no more candidate scenes remain.
    #[inline]
    pub(crate) fn close(self) -> ClosedFold<T> {
        let widest_st = self.dtype_rule.resolve().unwrap_or(self.first_st);
        ClosedFold {
            fold: self.fold,
            first_st: self.first_st,
            widest_st,
        }
    }
}

impl<T: Sample> ClosedFold<T> {
    /// Consume this closed fold into its underlying [`Fold<T>`], first-scene [`SampleType`],
    /// and associatively promoted widest [`SampleType`].
    #[inline]
    pub(crate) fn into_parts(self) -> (Fold<T>, SampleType, SampleType) {
        (self.fold, self.first_st, self.widest_st)
    }

    /// Finalize on CPU, returning `(Selected<T>, first_st, widest_st)`.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Option<(Selected<T>, SampleType, SampleType)> {
        let (fold, first_st, widest_st) = self.into_parts();
        fold.finish().map(|sel| (sel, first_st, widest_st))
    }
}

#[cfg(test)]
mod tests {
    use cogzilla_kernel::pixel_selection::{Fold, Selection};
    use cogzilla_raster::SampleType;

    use super::{FoldStep, OpenFold, initial_mosaic_ahead, ramp_mosaic_ahead};
    use crate::array_type::DtypeRule;
    use crate::mosaic::engine::{composite_float_first, composite_rgba_first};

    #[test]
    fn open_fold_transitions_to_done_on_full_first_coverage_and_promotes_dtype_associatively() {
        let fold = Fold::<f32>::try_new(Selection::First, 1, 4, None).expect("valid fold");
        let mut s1_rule = DtypeRule::of(SampleType::Uint16);
        s1_rule.insert(SampleType::Int16);
        let open = OpenFold::new(fold, SampleType::Uint16, s1_rule);

        // Partial scene (2 of 4 valid) with mixed [Uint16, Int16] stays Continue.
        let open = match open.push_scene([10.0, f32::NAN, 30.0, f32::NAN].into_iter(), s1_rule, true) {
            FoldStep::Continue(next) => next,
            FoldStep::Done(_) => panic!("partial coverage must not finish"),
        };

        // Second scene is Float32 and fills remaining pixels -> transitions to Done.
        let closed = match open.push_scene(
            [99.0, 20.0, 99.0, 40.0].into_iter(),
            DtypeRule::of(SampleType::Float32),
            false,
        ) {
            FoldStep::Done(closed) => closed,
            FoldStep::Continue(_) => panic!("full coverage must transition to Done"),
        };

        let (sel, first_st, widest_st) = closed.finish().unwrap();
        assert_eq!(first_st, SampleType::Uint16);
        // Associative DtypeRule across grouped scenes: ([Uint16, Int16]) + [Float32] -> Float32!
        assert_eq!(widest_st, SampleType::Float32);
        assert_eq!(sel.values, vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn per_scene_expression_staging_mean_of_square_equals_ten() {
        // Canonical PerScene staging: b1*b1 on scenes [2, 4] -> [4, 16] -> Mean = 10.0.
        let fold = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
        let f32_rule = DtypeRule::of(SampleType::Float32);
        let mut open = OpenFold::new(fold, SampleType::Float32, f32_rule);
        for v in [2.0f32, 4.0f32] {
            open = match open.push_scene([v * v].into_iter(), f32_rule, false) {
                FoldStep::Continue(next) => next,
                FoldStep::Done(_) => unreachable!(),
            };
        }
        let (sel, _, _) = open.close().finish().unwrap();
        assert!((sel.values[0] - 10.0).abs() < 1e-6);
    }

    #[test]
    fn first_selection_band2_alone_claims_whole_scene_tuple() {
        // 2 bands, 2 pixels:
        // Scene 1: pixel 0 has band1=NaN, band2=5.0 (valid!); pixel 1 has both NaN.
        // Scene 2: pixel 0 has band1=100.0, band2=200.0; pixel 1 has band1=7.0, band2=8.0.
        let mut canvas = vec![f32::NAN; 4];
        let mut filled_mask = vec![false; 2];
        let mut filled = 0usize;

        let s1: Vec<u8> = [f32::NAN, f32::NAN, 5.0f32, f32::NAN]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        composite_float_first::<f32, f32>(&mut canvas, &mut filled_mask, &s1, 2, 2, &mut filled);
        assert_eq!(filled, 1);
        assert!(filled_mask[0]);
        assert!(!filled_mask[1]);

        let s2: Vec<u8> = [100.0f32, 7.0, 200.0, 8.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        composite_float_first::<f32, f32>(&mut canvas, &mut filled_mask, &s2, 2, 2, &mut filled);
        assert_eq!(filled, 2);
        // Pixel 0 stayed owned by scene 1 (band1=NaN, band2=5.0), NOT mixed with scene 2's band1=100!
        assert!(canvas[0].is_nan());
        assert_eq!(canvas[2], 5.0);
        // Pixel 1 took scene 2 cleanly.
        assert_eq!(canvas[1], 7.0);
        assert_eq!(canvas[3], 8.0);
    }

    #[test]
    fn partially_transparent_first_scene_stops_discovery_while_auto_stays_png() {
        let mut canvas = vec![0u8; 4 * 4];
        let mut filled = 0usize;
        let mut opaque = 0usize;
        // Every pixel has alpha = 128 (> 0, < 255).
        let semi: Vec<u8> = [10u8, 20, 30, 128].repeat(4);
        composite_rgba_first(&mut canvas, &semi, &mut filled, &mut opaque);
        // Discovery stops because all 4 pixels are claimed (filled == 4)...
        assert_eq!(filled, 4);
        // ...while opaque == 0 so Auto format MUST emit PNG (not JPEG).
        assert_eq!(opaque, 0);
        let (_, ct) = crate::encode::encode_auto_image(2, 2, &canvas, 85, true);
        assert_eq!(ct, "image/png");
    }

    #[test]
    fn lazy_first_starts_at_two_on_small_tiles_one_on_large_and_ramps() {
        assert_eq!(initial_mosaic_ahead(Selection::First, true, 8), 2);
        assert_eq!(initial_mosaic_ahead(Selection::First, true, 1), 1);
        assert_eq!(initial_mosaic_ahead(Selection::First, false, 8), 1);
        assert_eq!(initial_mosaic_ahead(Selection::Mean, true, 8), 8);
        assert_eq!(initial_mosaic_ahead(Selection::Mean, false, 8), 1);
        assert_eq!(ramp_mosaic_ahead(1, 8), 2);
        assert_eq!(ramp_mosaic_ahead(2, 8), 4);
        assert_eq!(ramp_mosaic_ahead(4, 8), 8);
        assert_eq!(ramp_mosaic_ahead(8, 8), 8);
    }
}
