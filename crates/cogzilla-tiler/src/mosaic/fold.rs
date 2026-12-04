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

use crate::array_type::DtypeRule;
use crate::error::TilerError;
use crate::mosaic::engine::{
    composite_float_first, composite_rgba_first, is_skippable_scene_error,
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

/// Unified front-to-back (`Selection::First`) pixel accumulator across RGBA, `f32`, and `f64`
/// mosaic compositing loops (`engine.rs`, `reader.rs`, `render_ops.rs`, `composite_ops.rs`).
///
/// Preserves exact per-pixel RGBA semantics (claiming pixels with `alpha > 0` while tracking
/// `opaque` pixels with `alpha == 255` separately) and exact bandwise float semantics (claiming
/// the whole band tuple for a pixel as soon as any band is finite), while keeping `f64` input
/// width separate from associative output [`DtypeRule`] promotion.
pub(crate) enum FirstAccumulator {
    Rgba {
        buf: Vec<u8>,
        filled: usize,
        opaque: usize,
        n_px: usize,
    },
    F32 {
        bands: Option<usize>,
        buf: Vec<f32>,
        filled_mask: Vec<bool>,
        filled: usize,
        n_px: usize,
    },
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
    /// Allocate an RGBA front-to-back accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn rgba(n_px: usize) -> Self {
        Self::Rgba {
            buf: vec![0u8; n_px.saturating_mul(4)],
            filled: 0,
            opaque: 0,
            n_px,
        }
    }

    /// Allocate a lazily-sized `f32` front-to-back accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn f32(n_px: usize) -> Self {
        Self::F32 {
            bands: None,
            buf: Vec::new(),
            filled_mask: vec![false; n_px],
            filled: 0,
            n_px,
        }
    }

    /// Allocate an eagerly-sized `f32` front-to-back accumulator for `bands * n_px` samples.
    #[inline]
    pub(crate) fn f32_with_bands(bands: usize, n_px: usize) -> Self {
        Self::F32 {
            bands: Some(bands),
            buf: vec![f32::NAN; bands.saturating_mul(n_px)],
            filled_mask: vec![false; n_px],
            filled: 0,
            n_px,
        }
    }

    /// Allocate a lazily-sized `f64` front-to-back accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn f64(n_px: usize) -> Self {
        Self::F64 {
            bands: None,
            buf: Vec::new(),
            filled_mask: vec![false; n_px],
            filled: 0,
            n_px,
            dtype_rule: DtypeRule::empty(),
        }
    }

    /// Allocate an eagerly-sized `f64` front-to-back accumulator for `bands * n_px` samples.
    #[inline]
    pub(crate) fn f64_with_bands(bands: usize, n_px: usize) -> Self {
        Self::F64 {
            bands: Some(bands),
            buf: vec![f64::NAN; bands.saturating_mul(n_px)],
            filled_mask: vec![false; n_px],
            filled: 0,
            n_px,
            dtype_rule: DtypeRule::empty(),
        }
    }

    /// Number of pixels claimed so far.
    #[inline]
    pub(crate) fn filled(&self) -> usize {
        match self {
            Self::Rgba { filled, .. }
            | Self::F32 { filled, .. }
            | Self::F64 { filled, .. } => *filled,
        }
    }

    /// Returns `true` when every pixel in the target grid has been claimed.
    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Rgba { filled, n_px, .. }
            | Self::F32 { filled, n_px, .. }
            | Self::F64 { filled, n_px, .. } => *filled >= *n_px,
        }
    }

    /// Returns `true` for an RGBA accumulator whose claimed pixels are all opaque (`alpha == 255`).
    #[inline]
    pub(crate) fn is_opaque(&self) -> bool {
        match self {
            Self::Rgba { opaque, n_px, .. } => *opaque == *n_px,
            Self::F32 { .. } | Self::F64 { .. } => false,
        }
    }

    /// Merge an uncollapsed [`DtypeRule`] from one scene's source assets into an `F64` accumulator.
    #[inline]
    pub(crate) fn merge_dtype(&mut self, rule: DtypeRule) {
        if let Self::F64 { dtype_rule, .. } = self {
            *dtype_rule = dtype_rule.merge(rule);
        }
    }

    /// Composite one RGBA scene slice (`n_px * 4` bytes) front-to-back.
    /// Returns `false` if the slice length does not match `n_px * 4`.
    #[inline]
    pub(crate) fn push_rgba(&mut self, scene_rgba: &[u8]) -> bool {
        let Self::Rgba {
            buf,
            filled,
            opaque,
            n_px,
        } = self
        else {
            debug_assert!(false, "push_rgba called on non-Rgba FirstAccumulator");
            return false;
        };
        if scene_rgba.len() != n_px.saturating_mul(4) {
            return false;
        }
        composite_rgba_first(buf, scene_rgba, filled, opaque);
        true
    }

    /// Composite one `f32` CHW scene byte slice front-to-back, lazily initializing band count on
    /// the first valid scene and skipping scenes with mismatched band counts.
    #[inline]
    pub(crate) fn push_f32_bytes(&mut self, raw: &[u8]) -> bool {
        let Self::F32 {
            bands,
            buf,
            filled_mask,
            filled,
            n_px,
        } = self
        else {
            debug_assert!(false, "push_f32_bytes called on non-F32 FirstAccumulator");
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
        let acc_nb = match bands {
            Some(b) => *b,
            None => {
                *bands = Some(nb);
                buf.resize(nb * n_px, f32::NAN);
                nb
            }
        };
        if acc_nb != nb {
            return false;
        }
        composite_float_first::<f32, f32>(buf, filled_mask, raw, nb, n_px, filled);
        true
    }

    /// Composite one `f32` CHW scene byte slice front-to-back, claiming a pixel only when at
    /// least one band is finite (`is_finite()`, excluding `±inf` as well as `NaN`) so an
    /// overflowing front-scene expression cannot hide a finite rear-scene value.
    #[inline]
    pub(crate) fn push_f32_bytes_finite(&mut self, raw: &[u8]) -> bool {
        let Self::F32 {
            bands,
            buf,
            filled_mask,
            filled,
            n_px,
        } = self
        else {
            debug_assert!(false, "push_f32_bytes_finite called on non-F32 FirstAccumulator");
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
        let acc_nb = match bands {
            Some(b) => *b,
            None => {
                *bands = Some(nb);
                buf.resize(nb * n_px, f32::NAN);
                nb
            }
        };
        if acc_nb != nb {
            return false;
        }
        for i in 0..n_px {
            if filled_mask[i] {
                continue;
            }
            let mut any_finite = false;
            for b in 0..nb {
                let off = (b * n_px + i) * 4;
                let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if v.is_finite() {
                    any_finite = true;
                    break;
                }
            }
            if any_finite {
                for b in 0..nb {
                    let off = (b * n_px + i) * 4;
                    buf[b * n_px + i] =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                }
                filled_mask[i] = true;
                *filled += 1;
            }
        }
        true
    }

    /// Composite one exact-width `f64` CHW scene byte slice front-to-back (bbox paths), validating
    /// `expected_nb * h * w * 8` byte length strictly.
    pub(crate) fn push_f64_bytes_exact(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
    ) -> Result<bool, TilerError> {
        let Self::F64 {
            bands,
            buf,
            filled_mask,
            filled,
            n_px,
            ..
        } = self
        else {
            debug_assert!(false, "push_f64_bytes_exact called on non-F64 FirstAccumulator");
            return Ok(false);
        };
        let n_px = *n_px;
        if n_px == 0 {
            return Ok(false);
        }
        let expected_nb = expected_nb.max(1);
        crate::buffer::ChwShape::new(expected_nb, h, w).validate_byte_len(8, raw.len())?;
        let acc_nb = match bands {
            Some(b) => *b,
            None => {
                *bands = Some(expected_nb);
                buf.resize(expected_nb * n_px, f64::NAN);
                expected_nb
            }
        };
        if acc_nb != expected_nb {
            return Ok(false);
        }
        composite_float_first::<f64, f64>(buf, filled_mask, raw, expected_nb, n_px, filled);
        Ok(true)
    }

    /// Composite one `f64` (or widened `f32`) CHW scene byte slice into an eagerly-sized `F64`
    /// accumulator (engine XYZ tile path).
    #[inline]
    pub(crate) fn push_f64_or_widened_f32_bytes(&mut self, raw: &[u8]) {
        let Self::F64 {
            bands: Some(nb),
            buf,
            filled_mask,
            filled,
            n_px,
            ..
        } = self
        else {
            debug_assert!(
                false,
                "push_f64_or_widened_f32_bytes requires eagerly-sized F64 FirstAccumulator"
            );
            return;
        };
        let nb = *nb;
        let n_px = *n_px;
        if raw.len() == nb * n_px * 8 {
            composite_float_first::<f64, f64>(buf, filled_mask, raw, nb, n_px, filled);
        } else {
            composite_float_first::<f32, f64>(buf, filled_mask, raw, nb, n_px, filled);
        }
    }

    /// Consume an `Rgba` accumulator into `(buf, filled, opaque)`.
    #[inline]
    pub(crate) fn into_rgba(self) -> (Vec<u8>, usize, usize) {
        match self {
            Self::Rgba {
                buf,
                filled,
                opaque,
                ..
            } => (buf, filled, opaque),
            _ => panic!("into_rgba called on non-Rgba FirstAccumulator"),
        }
    }

    /// Consume an `F32` accumulator into `(bands, buf, filled_mask, filled)`, allocating a
    /// `default_bands` all-NaN buffer if no scene initialized the accumulator.
    #[inline]
    pub(crate) fn into_f32(self, default_bands: usize) -> (usize, Vec<f32>, Vec<bool>, usize) {
        match self {
            Self::F32 {
                bands,
                buf,
                filled_mask,
                filled,
                n_px,
            } => match bands {
                Some(nb) => (nb, buf, filled_mask, filled),
                None => (
                    default_bands,
                    vec![f32::NAN; default_bands.saturating_mul(n_px)],
                    filled_mask,
                    filled,
                ),
            },
            _ => panic!("into_f32 called on non-F32 FirstAccumulator"),
        }
    }

    /// Consume an `F64` accumulator into `(bands, buf, filled_mask, filled, resolved_sample_type)`,
    /// allocating a `default_bands` all-NaN buffer if no scene initialized the accumulator.
    #[inline]
    pub(crate) fn into_f64(
        self,
        default_bands: usize,
    ) -> (usize, Vec<f64>, Vec<bool>, usize, Option<SampleType>) {
        match self {
            Self::F64 {
                bands,
                buf,
                filled_mask,
                filled,
                n_px,
                dtype_rule,
            } => {
                let st = dtype_rule.resolve();
                match bands {
                    Some(nb) => (nb, buf, filled_mask, filled, st),
                    None => (
                        default_bands,
                        vec![f64::NAN; default_bands.saturating_mul(n_px)],
                        filled_mask,
                        filled,
                        st,
                    ),
                }
            }
            _ => panic!("into_f64 called on non-F64 FirstAccumulator"),
        }
    }
}

/// Outcome of rendering one scene inside a mosaic loop.
pub(crate) enum SceneRenderStep {
    /// Scene rendered bytes successfully.
    Rendered(Bytes),
    /// Scene opened successfully, but its footprint did not intersect the requested tile/bbox
    /// (render-time `TilerError::NotFound`). Distinct from open-time `NotFound` (asset failure).
    OutOfBounds,
    /// Scene failed with a skippable per-scene error (open failure, I/O error, etc.).
    Skipped,
}

/// Unified per-scene status, error, and asset tracker across mosaic compositing loops.
///
/// Tracks `rendered_any`, `saw_oob`, `last_err`, `used_assets`, and `failed_assets` in catalog
/// order, distinguishing open-time `NotFound` (asset failure) from render-time `NotFound`
/// ([`SceneRenderStep::OutOfBounds`]).
#[derive(Default)]
pub(crate) struct SceneErrorTracker {
    rendered_any: bool,
    saw_oob: bool,
    last_err: Option<TilerError>,
    used_assets: Vec<String>,
    failed_assets: Vec<String>,
}

#[allow(dead_code)]
impl SceneErrorTracker {
    /// Observe a [`SceneRenderStep`], updating `rendered_any` / `saw_oob` and returning the
    /// rendered bytes if present.
    #[inline]
    pub(crate) fn observe(&mut self, step: SceneRenderStep) -> Option<Bytes> {
        match step {
            SceneRenderStep::Rendered(bytes) => {
                self.rendered_any = true;
                Some(bytes)
            }
            SceneRenderStep::OutOfBounds => {
                self.saw_oob = true;
                None
            }
            SceneRenderStep::Skipped => None,
        }
    }

    /// Record that a scene rendered successfully when bytes are handled out-of-band.
    #[inline]
    pub(crate) fn record_rendered(&mut self) {
        self.rendered_any = true;
    }

    /// Record that a scene opened successfully but was out of bounds of the requested window.
    #[inline]
    pub(crate) fn record_oob(&mut self) {
        self.saw_oob = true;
    }

    /// Record a scene's asset URLs as contributing to the mosaic in catalog order.
    #[inline]
    pub(crate) fn record_used(&mut self, scene: &[String]) {
        self.used_assets.extend(scene.iter().cloned());
    }

    /// Classify an open-time error: open-time `NotFound` is an asset failure (never `OutOfBounds`).
    /// Returns `Ok(())` when the error is skippable and tolerated, or `Err(err)` otherwise.
    pub(crate) fn record_open_error(
        &mut self,
        scene: &[String],
        err: TilerError,
        tolerate_failure: bool,
        redact_urls: bool,
    ) -> Result<(), TilerError> {
        if tolerate_failure && is_skippable_scene_error(&err) {
            if redact_urls {
                self.failed_assets
                    .extend(scene.iter().map(|u| cogzilla_io::redact_http_url(u)));
            } else {
                self.failed_assets.extend(scene.iter().cloned());
            }
            self.last_err = Some(err);
            Ok(())
        } else {
            Err(err)
        }
    }

    /// Classify a per-scene render result: render-time `NotFound` maps to
    /// [`SceneRenderStep::OutOfBounds`], while other skippable errors record the scene as failed.
    pub(crate) fn classify_render(
        &mut self,
        res: Result<Bytes, TilerError>,
        scene: &[String],
        tolerate_failure: bool,
    ) -> Result<SceneRenderStep, TilerError> {
        match res {
            Ok(bytes) => Ok(SceneRenderStep::Rendered(bytes)),
            Err(TilerError::NotFound(_)) => Ok(SceneRenderStep::OutOfBounds),
            Err(e) if tolerate_failure && is_skippable_scene_error(&e) => {
                self.failed_assets.extend(scene.iter().cloned());
                self.last_err = Some(e);
                Ok(SceneRenderStep::Skipped)
            }
            Err(e) => Err(e),
        }
    }

    /// Merge a per-scene worker tracker into this catalog-ordered tracker.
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

    /// Returns `true` if at least one scene rendered or opened cleanly out-of-bounds.
    #[inline]
    pub(crate) fn any_ok(&self) -> bool {
        self.rendered_any || self.saw_oob
    }

    /// Returns `true` if at least one scene rendered bytes (excluding `OutOfBounds`-only scenes).
    #[inline]
    pub(crate) fn rendered_any(&self) -> bool {
        self.rendered_any
    }

    /// Returns `true` if at least one scene opened cleanly out-of-bounds.
    #[inline]
    pub(crate) fn saw_oob(&self) -> bool {
        self.saw_oob
    }

    /// Take the last recorded skippable error, if any.
    #[inline]
    pub(crate) fn take_last_err(&mut self) -> Option<TilerError> {
        self.last_err.take()
    }

    /// Drain recorded failed asset URLs into `out` in catalog order.
    #[inline]
    pub(crate) fn drain_failed_into(&mut self, out: &mut Vec<String>) {
        out.append(&mut self.failed_assets);
    }

    /// Consume this tracker into its failed asset URLs.
    #[inline]
    pub(crate) fn into_failed_assets(self) -> Vec<String> {
        self.failed_assets
    }

    /// Consume this tracker into `(used_assets, failed_assets)`.
    #[inline]
    pub(crate) fn into_assets(self) -> (Vec<String>, Vec<String>) {
        (self.used_assets, self.failed_assets)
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

    #[test]
    fn auto_format_effective_alpha_table_and_tracker_oob_vs_open_failure() {
        use super::SceneErrorTracker;
        use crate::encode::encode_mosaic_rgba_format;
        use crate::error::TilerError;
        use crate::plan::{RenderStyle, TilerOutputFormat};
        use cogzilla_kernel::DemAlgorithm;

        let plain_style = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let terrain_filled = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: Some(0.0),
            },
            math: None,
        };

        let cases: &[(&str, &RenderStyle, [u8; 8], bool, &str)] = &[
            // Palette / semi-transparent alpha 128 -> PNG
            ("palette_alpha_128", &plain_style, [10, 20, 30, 128, 40, 50, 60, 255], true, "image/png"),
            // Terrain nodata fill fills alpha=0 -> 255, leaving alpha=128 -> PNG
            ("terrain_alpha_0_128", &terrain_filled, [0, 0, 0, 0, 40, 50, 60, 128], true, "image/png"),
            // Terrain nodata fill fills alpha=0 -> 255, all surviving alpha=255 -> JPEG
            ("terrain_alpha_0_255", &terrain_filled, [0, 0, 0, 0, 40, 50, 60, 255], true, "image/jpeg"),
            // Opaque -> JPEG
            ("opaque", &plain_style, [10, 20, 30, 255, 40, 50, 60, 255], true, "image/jpeg"),
            // return_mask=false -> JPEG regardless of alpha
            ("return_mask_false", &plain_style, [0, 0, 0, 0, 40, 50, 60, 128], false, "image/jpeg"),
        ];
        for (name, style, rgba, return_mask, expected_ct) in cases {
            let (bytes, ct) = encode_mosaic_rgba_format(
                style,
                2,
                1,
                rgba,
                &TilerOutputFormat::Auto,
                *return_mask,
            );
            assert_eq!(ct, *expected_ct, "case {name}");
            if *expected_ct == "image/png" {
                assert_eq!(&bytes[..4], b"\x89PNG", "case {name} must emit PNG bytes");
            } else {
                assert_eq!(&bytes[..2], b"\xff\xd8", "case {name} must emit JPEG bytes");
            }
        }

        // Open-time NotFound is an asset failure (not OutOfBounds); render-time NotFound is OutOfBounds.
        let mut open_fail = SceneErrorTracker::default();
        let s1 = vec!["mem://missing.tif".to_string()];
        open_fail
            .record_open_error(&s1, TilerError::NotFound("missing".into()), true, false)
            .expect("tolerant mode skips open NotFound");
        assert!(!open_fail.any_ok());
        assert!(!open_fail.saw_oob());
        assert!(open_fail.take_last_err().is_some());
        assert_eq!(open_fail.into_failed_assets(), s1);

        let mut render_oob = SceneErrorTracker::default();
        let s2 = vec!["mem://oob.tif".to_string()];
        let step = render_oob
            .classify_render(Err(TilerError::NotFound("outside".into())), &s2, false)
            .expect("render NotFound is OutOfBounds even in strict mode");
        assert!(render_oob.observe(step).is_none());
        assert!(render_oob.any_ok());
        assert!(render_oob.saw_oob());
        assert!(!render_oob.rendered_any());
        assert!(render_oob.take_last_err().is_none());
        assert!(render_oob.into_failed_assets().is_empty());
    }
}
