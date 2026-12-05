//! Consuming mosaic reduction state machine (SM-3: `OpenFold<T>` -> `ClosedFold<T>`),
//! unified `Selection::First` pixel accumulator ([`FirstAccumulator`]), and unified
//! per-scene error/out-of-bounds tracker ([`SceneErrorTracker`]).
//!
//! Enforces by construction that once a pixel-selection reduction reaches completion (e.g.
//! `Selection::First` hits 100% pixel coverage), no further scenes can be pushed into the fold,
//! and tracks the promoted output [`SampleType`] associatively via [`DtypeRule`].

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Fold, Sample};
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
use cogzilla_kernel::pixel_selection::Selection;
#[cfg(test)]
use cogzilla_kernel::pixel_selection::Selected;
use cogzilla_raster::SampleType;

use crate::array_type::{DtypeRule, SceneRounding};
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::{
    FloatPixel, composite_float_first, composite_float_first_with, composite_rgba_first,
    is_skippable_scene_error,
};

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

/// Front-to-back (`Selection::First`) pixel accumulator for RGBA, `f32`, and `f64` mosaics.
pub(crate) enum FirstAccumulator {
    Rgba { buf: Vec<u8>, filled: usize, opaque: usize, n_px: usize },
    F32 { bands: Option<usize>, buf: Vec<f32>, filled_mask: Vec<bool>, filled: usize, n_px: usize },
    F64 {
        bands: Option<usize>,
        buf: Vec<f64>,
        filled_mask: Vec<bool>,
        filled: usize,
        n_px: usize,
        dtype_rule: DtypeRule,
    },
}

#[allow(dead_code)]
impl FirstAccumulator {
    #[inline]
    pub(crate) fn rgba(n_px: usize) -> Self {
        Self::Rgba { buf: vec![0u8; n_px.saturating_mul(4)], filled: 0, opaque: 0, n_px }
    }

    #[inline]
    pub(crate) fn f32(n_px: usize, bands: Option<usize>) -> Self {
        let buf = bands.map_or_else(Vec::new, |b| vec![f32::NAN; b.saturating_mul(n_px)]);
        Self::F32 { bands, buf, filled_mask: vec![false; n_px], filled: 0, n_px }
    }

    #[inline]
    pub(crate) fn f64(n_px: usize, bands: Option<usize>) -> Self {
        let buf = bands.map_or_else(Vec::new, |b| vec![f64::NAN; b.saturating_mul(n_px)]);
        Self::F64 {
            bands,
            buf,
            filled_mask: vec![false; n_px],
            filled: 0,
            n_px,
            dtype_rule: DtypeRule::empty(),
        }
    }

    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Rgba { filled, n_px, .. }
            | Self::F32 { filled, n_px, .. }
            | Self::F64 { filled, n_px, .. } => *filled >= *n_px,
        }
    }

    #[inline]
    pub(crate) fn merge_dtype(&mut self, rule: DtypeRule) {
        if let Self::F64 { dtype_rule, .. } = self {
            *dtype_rule = dtype_rule.merge(rule);
        }
    }

    #[inline]
    pub(crate) fn push_rgba(&mut self, scene_rgba: &[u8]) -> bool {
        let Self::Rgba { buf, filled, opaque, n_px } = self else {
            debug_assert!(false, "push_rgba on non-Rgba FirstAccumulator");
            return false;
        };
        if scene_rgba.len() != n_px.saturating_mul(4) {
            return false;
        }
        composite_rgba_first(buf, scene_rgba, filled, opaque);
        true
    }

    #[inline]
    pub(crate) fn push_f32_bytes(&mut self, raw: &[u8], finite_only: bool) -> bool {
        let Self::F32 { bands, buf, filled_mask, filled, n_px } = self else {
            debug_assert!(false, "push_f32_bytes on non-F32 FirstAccumulator");
            return false;
        };
        let n_px = *n_px;
        if n_px == 0 || !raw.len().is_multiple_of(n_px * 4) {
            return false;
        }
        let nb = raw.len() / (n_px * 4);
        if nb == 0 {
            return false;
        }
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(nb * n_px, f32::NAN);
            nb
        });
        if acc_nb != nb {
            return false;
        }
        if !finite_only {
            composite_float_first::<f32, f32>(buf, filled_mask, raw, nb, n_px, filled);
        } else {
            let read = |b, i| {
                let off = (b * n_px + i) * 4;
                f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
            };
            for i in 0..n_px {
                if !filled_mask[i] && (0..nb).any(|b| read(b, i).is_finite()) {
                    for b in 0..nb {
                        buf[b * n_px + i] = read(b, i);
                    }
                    filled_mask[i] = true;
                    *filled += 1;
                }
            }
        }
        true
    }

    /// Composite one scene's `f64` CHW bytes, putting its values through `round` first.
    pub(crate) fn push_f64_bytes_exact(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
    ) -> Result<bool, TilerError> {
        let Self::F64 { bands, buf, filled_mask, filled, n_px, .. } = self else {
            debug_assert!(false, "push_f64_bytes_exact on non-F64 FirstAccumulator");
            return Ok(false);
        };
        let n_px = *n_px;
        if n_px == 0 {
            return Ok(false);
        }
        let expected_nb = expected_nb.max(1);
        crate::buffer::ChwShape::new(expected_nb, h, w).validate_byte_len(8, raw.len())?;
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(expected_nb * n_px, f64::NAN);
            expected_nb
        });
        if acc_nb != expected_nb {
            return Ok(false);
        }
        composite_f64_first::<f64>(buf, filled_mask, raw, expected_nb, n_px, filled, round);
        Ok(true)
    }

    /// Composite one scene's `f64` (or, from a renderer that fell back, `f32`) CHW bytes,
    /// putting its values through `round` first.
    #[inline]
    pub(crate) fn push_f64_or_widened_f32_bytes(&mut self, raw: &[u8], round: Option<SceneRounding>) {
        let Self::F64 { bands: Some(nb), buf, filled_mask, filled, n_px, .. } = self else {
            debug_assert!(false, "push_f64_or_widened_f32_bytes requires sized F64 FirstAccumulator");
            return;
        };
        if raw.len() == *nb * *n_px * 8 {
            composite_f64_first::<f64>(buf, filled_mask, raw, *nb, *n_px, filled, round);
        } else {
            composite_f64_first::<f32>(buf, filled_mask, raw, *nb, *n_px, filled, round);
        }
    }

    #[inline]
    pub(crate) fn into_rgba(self) -> (Vec<u8>, usize, usize) {
        match self {
            Self::Rgba { buf, filled, opaque, .. } => (buf, filled, opaque),
            _ => panic!("into_rgba on non-Rgba FirstAccumulator"),
        }
    }

    #[inline]
    pub(crate) fn into_f32(self, default_bands: usize) -> (usize, Vec<f32>, Vec<bool>, usize) {
        let Self::F32 { bands, buf, filled_mask, filled, n_px } = self else {
            panic!("into_f32 on non-F32 FirstAccumulator");
        };
        let nb = bands.unwrap_or(default_bands);
        let buf = if bands.is_some() { buf } else { vec![f32::NAN; nb.saturating_mul(n_px)] };
        (nb, buf, filled_mask, filled)
    }

    #[inline]
    pub(crate) fn into_f64(
        self,
        default_bands: usize,
    ) -> (usize, Vec<f64>, Vec<bool>, usize, Option<SampleType>) {
        let Self::F64 { bands, buf, filled_mask, filled, n_px, dtype_rule } = self else {
            panic!("into_f64 on non-F64 FirstAccumulator");
        };
        let nb = bands.unwrap_or(default_bands);
        let buf = if bands.is_some() { buf } else { vec![f64::NAN; nb.saturating_mul(n_px)] };
        (nb, buf, filled_mask, filled, dtype_rule.resolve())
    }
}

/// [`composite_float_first`] into `f64`, with the scene's rounding when it has one.
fn composite_f64_first<Src: FloatPixel>(
    buf: &mut [f64],
    filled_mask: &mut [bool],
    raw: &[u8],
    nb: usize,
    n_px: usize,
    filled: &mut usize,
    round: Option<SceneRounding>,
) where
    f64: From<Src>,
{
    match round {
        Some(r) => composite_float_first_with::<Src, f64>(buf, filled_mask, raw, nb, n_px, filled, |v| r.apply(v)),
        None => composite_float_first::<Src, f64>(buf, filled_mask, raw, nb, n_px, filled),
    }
}

/// Per-scene status/error/asset tracker distinguishing open-time `NotFound` (failure) from
/// render-time `NotFound` (out-of-bounds).
#[derive(Default)]
pub(crate) struct SceneErrorTracker {
    pub(crate) rendered_any: bool,
    pub(crate) saw_oob: bool,
    pub(crate) last_err: Option<TilerError>,
    pub(crate) used_assets: Vec<String>,
    pub(crate) failed_assets: Vec<String>,
}

#[allow(dead_code)]
impl SceneErrorTracker {
    #[inline]
    pub(crate) fn any_ok(&self) -> bool {
        self.rendered_any || self.saw_oob
    }

    pub(crate) fn record_open_error(
        &mut self,
        scene: &[String],
        err: TilerError,
        tolerate_failure: bool,
        redact_urls: bool,
    ) -> Result<(), TilerError> {
        let err = match (err, scene.first()) {
            (TilerError::Io(io), Some(uri)) => asset_fetch_error(uri, io),
            (other, _) => other,
        };
        if tolerate_failure && is_skippable_scene_error(&err) {
            if redact_urls {
                self.failed_assets.extend(scene.iter().map(|u| cogzilla_io::redact_http_url(u)));
            } else {
                self.failed_assets.extend(scene.iter().cloned());
            }
            self.last_err = Some(err);
            Ok(())
        } else {
            Err(err)
        }
    }

    pub(crate) fn observe_render(
        &mut self,
        res: Result<Bytes, TilerError>,
        scene: &[String],
        tolerate_failure: bool,
    ) -> Result<Option<Bytes>, TilerError> {
        match res {
            Ok(bytes) => {
                self.rendered_any = true;
                Ok(Some(bytes))
            }
            Err(TilerError::NotFound(_)) => {
                self.saw_oob = true;
                Ok(None)
            }
            Err(e) if tolerate_failure && is_skippable_scene_error(&e) => {
                self.failed_assets.extend(scene.iter().cloned());
                self.last_err = Some(e);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.rendered_any |= other.rendered_any;
        self.saw_oob |= other.saw_oob;
        if let Some(err) = other.last_err {
            self.last_err = Some(err);
        }
        self.used_assets.extend(other.used_assets);
        self.failed_assets.extend(other.failed_assets);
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

        // Auto never picks a lossy format for terrain-encoded output, whatever its alpha.
        let terrain = crate::plan::RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: Some(0.0) },
            math: None,
        };
        for (rgba, mask) in [
            ([0, 0, 0, 0, 40, 50, 60, 128], true),
            ([0, 0, 0, 0, 40, 50, 60, 255], true),
            ([0, 0, 0, 0, 40, 50, 60, 128], false),
        ] {
            let (_, ct) = crate::encode::encode_mosaic_rgba_format(
                &terrain, 2, 1, &rgba, &crate::plan::TilerOutputFormat::Auto, mask,
            );
            assert_eq!(ct, "image/png");
        }

        // Open-time NotFound is a failure (!any_ok); render-time NotFound is OutOfBounds (any_ok).
        let s = vec!["mem://s.tif".to_string()];
        let mut t = super::SceneErrorTracker::default();
        t.record_open_error(&s, crate::error::TilerError::NotFound("x".into()), true, false).unwrap();
        assert!(!t.any_ok() && t.last_err.is_some() && t.failed_assets == s);
        let mut t = super::SceneErrorTracker::default();
        assert!(t.observe_render(Err(crate::error::TilerError::NotFound("oob".into())), &s, false).unwrap().is_none());
        assert!(t.any_ok() && !t.rendered_any && t.failed_assets.is_empty());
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
