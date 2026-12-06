//! Consuming mosaic reduction state machine (SM-3: `OpenFold<T>` -> `ClosedFold<T>`),
//! unified `Selection::First` pixel accumulator ([`FirstAccumulator`]), and unified
//! per-scene error/out-of-bounds tracker ([`SceneErrorTracker`]).
//!
//! Enforces by construction that once a pixel-selection reduction reaches completion (e.g.
//! `Selection::First` hits 100% pixel coverage), no further scenes can be pushed into the fold,
//! and tracks the promoted output [`SampleType`] associatively via [`DtypeRule`].

use bytes::Bytes;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::OpenedCog;
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::pixel_selection::{Fold, Sample, Selected, Selection};
use cogzilla_raster::SampleType;

use crate::array_type::{DtypeRule, SceneRounding};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::block_store::CogBlockStore;
use crate::cog::BandRequest;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::{
    FloatPixel, composite_float_first, composite_float_first_with, composite_rgba_first,
    is_skippable_scene_error,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::mosaic::gpu::FoldGpuExt;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::mosaic::render_ops::{
    RawSceneFoldParams, push_raw_f32_scene_to_fold, push_raw_f64_scene_to_fold,
};
use crate::plan::RenderStyle;

/// Keep selected samples in the same integer representation as the COG bbox sampler.
pub(super) enum IntegerFold {
    Signed(Fold<Option<i64>>),
    Unsigned(Fold<Option<u64>>),
}

impl IntegerFold {
    pub(super) fn push(&mut self, scene: crate::exact_f64::ExactSamples) -> bool {
        use crate::exact_f64::ExactSamples;
        match (self, scene) {
            (Self::Signed(f), ExactSamples::Signed(v)) => f.add_pixels(&v, true),
            (Self::Unsigned(f), ExactSamples::Unsigned(v)) => f.add_pixels(&v, true),
            _ => unreachable!("scene and fold use the same dtype"),
        }
    }

    pub(super) fn finish(self) -> Option<(crate::exact_f64::ExactSamples, usize)> {
        use crate::exact_f64::ExactSamples;
        match self {
            Self::Signed(f) => {
                let s = f.finish()?;
                Some((ExactSamples::Signed(s.values), s.bands))
            }
            Self::Unsigned(f) => {
                let s = f.finish()?;
                Some((ExactSamples::Unsigned(s.values), s.bands))
            }
        }
    }
}

/// Initial read-ahead concurrency window for a mosaic [`Selection`].
///
/// - Large windows (`allow_eager == false`) always start at `1` to keep memory and I/O bounded.
/// - Small tiles (`allow_eager == true`) with [`Selection::First`] start at `2` (capped by
///   `max_ahead`) — keeping both 1-scene tiles and 2-scene swath seams at 1 RTT while cutting
///   read amplification 4× vs. eager 8 on full-coverage tiles, then ramping `2 -> 4 -> 8` via
///   [`ramp_mosaic_ahead`] if still incomplete.
/// - Reducers that require every scene open up to `max_ahead` eagerly on small tiles.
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

impl<T: Sample> FoldStep<T> {
    /// Whether this fold has already reached completion.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_done(&self) -> bool {
        matches!(self, Self::Done(_))
    }

    /// Consume this step into a [`ClosedFold<T>`], closing it if still open.
    #[inline]
    pub(crate) fn into_closed(self) -> ClosedFold<T> {
        match self {
            Self::Continue(open) => open.close(),
            Self::Done(closed) => closed,
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn fold_ref(&self) -> &Fold<T> {
        match self {
            Self::Continue(open) => &open.fold,
            Self::Done(closed) => &closed.fold,
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn widest_sample_type(&self) -> SampleType {
        match self {
            Self::Continue(open) => open.dtype_rule.resolve().unwrap_or(open.first_st),
            Self::Done(closed) => closed.widest_st,
        }
    }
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
    /// uncollapsed [`DtypeRule`] bitset (stored unchanged so resolved intermediates are never
    /// reinserted into the associative bitset).
    #[inline]
    pub(crate) fn new(fold: Fold<T>, first_st: SampleType, dtype_rule: DtypeRule) -> Self {
        Self { fold, first_st, dtype_rule }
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

    /// Whether every output pixel has been claimed by at least one scene.
    ///
    /// For [`Self::Rgba`], a partially transparent first scene (`0 < alpha < 255`) claims the
    /// pixel and stops further scene discovery (`is_complete() == true`) even though
    /// [`Self::is_all_opaque`] remains `false` (so `Auto` output still selects PNG).
    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Rgba { filled, n_px, .. }
            | Self::F32 { filled, n_px, .. }
            | Self::F64 { filled, n_px, .. } => *filled >= *n_px,
        }
    }

    /// Whether every output pixel is fully opaque (`alpha == 255` for RGBA, or filled for float).
    #[inline]
    pub(crate) fn is_all_opaque(&self) -> bool {
        match self {
            Self::Rgba { opaque, n_px, .. } => *opaque >= *n_px,
            Self::F32 { filled, n_px, .. } | Self::F64 { filled, n_px, .. } => *filled >= *n_px,
        }
    }

    /// Whether at least one output pixel remains unfilled (`n_px > 0 && filled < n_px`).
    #[inline]
    pub(crate) fn has_unfilled(&self) -> bool {
        match self {
            Self::Rgba { filled, n_px, .. }
            | Self::F32 { filled, n_px, .. }
            | Self::F64 { filled, n_px, .. } => *n_px > 0 && *filled < *n_px,
        }
    }

    #[inline]
    pub(crate) fn merge_dtype(&mut self, rule: DtypeRule) {
        if let Self::F64 { dtype_rule, .. } = self {
            *dtype_rule = dtype_rule.merge(rule);
        }
    }

    /// Composite one RGBA scene onto the canvas.
    ///
    /// Returns `true` if `scene_rgba` had the expected byte length and was composited, or `false`
    /// on length mismatch. Callers must query [`Self::is_complete`] or [`Self::is_all_opaque`]
    /// separately for coverage/early-exit decisions.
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
    fn push_f32_planes(
        &mut self,
        body: &[u8],
        nb: usize,
        mut alpha_out: Option<&mut [f32]>,
        finite_only: bool,
    ) -> bool {
        let Self::F32 { bands, buf, filled_mask, filled, n_px } = self else {
            debug_assert!(false, "push_f32 on non-F32 FirstAccumulator");
            return false;
        };
        let n_px = *n_px;
        if n_px == 0 || nb == 0 || *bands.get_or_insert_with(|| { buf.resize(nb * n_px, f32::NAN); nb }) != nb {
            return false;
        }
        if alpha_out.is_none() && !finite_only {
            composite_float_first::<f32, f32>(buf, filled_mask, body, nb, n_px, filled);
            return true;
        }
        let read = |plane: usize, i: usize| {
            let off = (plane * n_px + i) * 4;
            f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]])
        };
        for i in 0..n_px {
            if filled_mask[i] {
                continue;
            }
            let claim = match alpha_out.as_deref_mut() {
                Some(a_buf) => {
                    let a = read(nb, i);
                    if a.is_finite() && a > 0.0 && (0..nb).any(|b| !read(b, i).is_nan()) {
                        a_buf[i] = a;
                        true
                    } else {
                        false
                    }
                }
                None => (0..nb).any(|b| read(b, i).is_finite()),
            };
            if claim {
                for b in 0..nb {
                    buf[b * n_px + i] = read(b, i);
                }
                filled_mask[i] = true;
                *filled += 1;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn push_f32_bytes(&mut self, raw: &[u8], finite_only: bool) -> bool {
        let Self::F32 { n_px, .. } = *self else {
            debug_assert!(false, "push_f32_bytes on non-F32 FirstAccumulator");
            return false;
        };
        if n_px == 0 || !raw.len().is_multiple_of(n_px * 4) {
            return false;
        }
        self.push_f32_planes(raw, raw.len() / (n_px * 4), None, finite_only)
    }

    /// Composite one scene's f32 `.npy` `(nb + 1, H, W)` buffer (where the trailing plane is
    /// continuous `0.0..=255.0` alpha), copying the winning scene's alpha into `alpha_out`.
    pub(crate) fn push_f32_npy_with_alpha(&mut self, raw: &[u8], h: usize, w: usize, alpha_out: &mut [f32]) -> bool {
        let Self::F32 { n_px, .. } = *self else {
            debug_assert!(false, "push_f32_npy_with_alpha on non-F32 FirstAccumulator");
            return false;
        };
        if n_px == 0 || alpha_out.len() != n_px {
            return false;
        }
        let Some((shape, start)) = cogzilla_raster::f32_npy_shape(raw) else { return false };
        let [planes, nh, nw] = shape[..] else { return false };
        if nh != h || nw != w || planes < 2 || raw.len() - start != planes * n_px * 4 {
            return false;
        }
        self.push_f32_planes(&raw[start..], planes - 1, Some(alpha_out), false)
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
        self.push_f64_bytes_exact_with_alpha(raw, expected_nb, h, w, round, None)
    }

    /// Composite one scene's `f64` CHW bytes, setting `alpha_out[i] = 255.0` for newly filled pixels.
    pub(crate) fn push_f64_bytes_exact_with_alpha(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: Option<&mut [f32]>,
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
        if let Some(alpha_out) = alpha_out.filter(|a| a.len() == n_px) {
            self.push_f64_bytes_with_optional_scene_alpha(raw, expected_nb, round, None, alpha_out);
        } else {
            composite_f64_first::<f64>(buf, filled_mask, raw, expected_nb, n_px, filled, round);
        }
        Ok(true)
    }

    /// Composite one scene's `f64` CHW bytes using continuous alpha extracted from a companion
    /// f32 `.npy` `(nb + 1, H, W)` buffer (for wide-source scenes that also carry an alpha band).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_f64_bytes_with_npy_alpha(
        &mut self,
        raw_f64: &[u8],
        alpha_npy: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: &mut [f32],
    ) -> Result<bool, TilerError> {
        let Self::F64 { bands, buf, n_px, .. } = self else {
            debug_assert!(false, "push_f64_bytes_with_npy_alpha on non-F64 FirstAccumulator");
            return Ok(false);
        };
        let n_px = *n_px;
        if n_px == 0 || alpha_out.len() != n_px {
            return Ok(false);
        }
        let expected_nb = expected_nb.max(1);
        crate::buffer::ChwShape::new(expected_nb, h, w).validate_byte_len(8, raw_f64.len())?;
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(expected_nb * n_px, f64::NAN);
            expected_nb
        });
        if acc_nb != expected_nb {
            return Ok(false);
        }
        let scene_alpha = cogzilla_raster::f32_npy_shape(alpha_npy).and_then(|(shape, start)| {
            let [planes, nh, nw] = shape[..] else { return None };
            if nh == h && nw == w && planes >= 2 && alpha_npy.len() - start == planes * n_px * 4 {
                Some(&alpha_npy[start + (planes - 1) * n_px * 4..])
            } else {
                None
            }
        });
        self.push_f64_bytes_with_optional_scene_alpha(raw_f64, expected_nb, round, scene_alpha, alpha_out);
        Ok(true)
    }

    fn push_f64_bytes_with_optional_scene_alpha(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        round: Option<SceneRounding>,
        scene_alpha_f32_le: Option<&[u8]>,
        alpha_out: &mut [f32],
    ) {
        let Self::F64 { buf, filled_mask, filled, n_px, .. } = self else { return };
        let n_px = *n_px;
        let chunks = raw.as_chunks::<8>().0;
        let alpha_chunks = scene_alpha_f32_le.map(|b| b.as_chunks::<4>().0);
        for i in 0..n_px {
            if filled_mask[i] {
                continue;
            }
            let (valid, a) = if let Some(ac) = alpha_chunks {
                let a = f32::from_le_bytes(ac[i]);
                (a.is_finite() && a > 0.0, a)
            } else {
                let mut any = false;
                for b in 0..expected_nb {
                    if !f64::from_le_bytes(chunks[b * n_px + i]).is_nan() {
                        any = true;
                        break;
                    }
                }
                (any, 255.0)
            };
            if valid {
                for b in 0..expected_nb {
                    let v = f64::from_le_bytes(chunks[b * n_px + i]);
                    buf[b * n_px + i] = round.map_or(v, |r| r.apply(v));
                }
                filled_mask[i] = true;
                alpha_out[i] = a;
                *filled += 1;
            }
        }
    }

    /// Composite one scene's f32 `.npy` `(nb + 1, H, W)` buffer (trailing continuous `0.0..=255.0`
    /// alpha plane) into an `F64` accumulator, copying each winning pixel's alpha into `alpha_out`.
    pub(crate) fn push_f32_npy_into_f64_with_alpha(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: &mut [f32],
    ) -> Result<bool, TilerError> {
        let Self::F64 { bands, buf, filled_mask, filled, n_px, .. } = self else {
            debug_assert!(false, "push_f32_npy_into_f64_with_alpha on non-F64 FirstAccumulator");
            return Ok(false);
        };
        let n_px = *n_px;
        if n_px == 0 || alpha_out.len() != n_px {
            return Ok(false);
        }
        let Some((shape, start)) = cogzilla_raster::f32_npy_shape(raw) else {
            return Ok(false);
        };
        let [planes, nh, nw] = shape[..] else {
            return Ok(false);
        };
        if nh != h || nw != w || planes < 2 || raw.len() - start != planes * n_px * 4 {
            return Ok(false);
        }
        let nb = planes - 1;
        if nb != expected_nb.max(1) {
            return Ok(false);
        }
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(nb * n_px, f64::NAN);
            nb
        });
        if acc_nb != nb {
            return Ok(false);
        }
        let chunks = raw[start..].as_chunks::<4>().0;
        let alpha_base = nb * n_px;
        for i in 0..n_px {
            if filled_mask[i] {
                continue;
            }
            let a = f32::from_le_bytes(chunks[alpha_base + i]);
            if a.is_finite() && a > 0.0 {
                for b in 0..nb {
                    let v = f64::from(f32::from_le_bytes(chunks[b * n_px + i]));
                    buf[b * n_px + i] = round.map_or(v, |r| r.apply(v));
                }
                filled_mask[i] = true;
                alpha_out[i] = a;
                *filled += 1;
            }
        }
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

    pub(crate) fn observe_render<T>(
        &mut self,
        res: Result<T, TilerError>,
        scene: &[String],
        tolerate_failure: bool,
    ) -> Result<Option<T>, TilerError> {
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

    pub(crate) fn finish_temporal_window(
        self,
        window_idx: usize,
        failed_assets: &mut Vec<String>,
    ) -> Result<(), TilerError> {
        if !self.rendered_any
            && let Some(err) = self.last_err
        {
            return Err(err);
        }
        failed_assets.extend(
            self.failed_assets
                .into_iter()
                .map(|u| format!("t{}:{u}", window_idx + 1)),
        );
        Ok(())
    }
}

/// Whether `bands_1based` selects every data band `1..=data_bands` in order.
#[inline]
pub(crate) fn is_full_identity_band_list(bands_1based: &[u16], data_bands: u16) -> bool {
    bands_1based.len() == usize::from(data_bands)
        && bands_1based
            .iter()
            .enumerate()
            .all(|(i, &b)| usize::from(b) == i + 1)
}

/// Whether a [`RenderStyle`] reads all `data_bands` in identity order `1..=data_bands`.
#[inline]
#[allow(dead_code)]
pub(crate) fn style_is_full_identity_bands(style: &RenderStyle, data_bands: u16) -> bool {
    match style {
        RenderStyle::SingleBand { band_1based, .. } => {
            is_full_identity_band_list(&[*band_1based], data_bands)
        }
        RenderStyle::Rgb { bands_1based, .. } => {
            is_full_identity_band_list(bands_1based, data_bands)
        }
        RenderStyle::MultiBand { bands_1based } => {
            is_full_identity_band_list(bands_1based, data_bands)
        }
        _ => false,
    }
}

/// Whether a [`BandRequest`] reads all `data_bands` in identity order `1..=data_bands`.
#[inline]
#[allow(dead_code)]
pub(crate) fn band_request_is_full_identity(bands: &BandRequest, data_bands: u16) -> bool {
    match bands {
        BandRequest::Single { band_1based, .. } => {
            is_full_identity_band_list(&[*band_1based], data_bands)
        }
        BandRequest::Rgb { bands_1based, .. } => {
            is_full_identity_band_list(bands_1based, data_bands)
        }
        BandRequest::MultiBand { bands_1based } => {
            is_full_identity_band_list(bands_1based, data_bands)
        }
        _ => false,
    }
}

/// Whether every pixel in an RGBA buffer is fully opaque (`alpha == 255`).
#[inline]
#[allow(dead_code)]
pub(crate) fn rgba_is_all_opaque(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4).all(|px| px[3] == 255)
}

/// Whether every non-transparent pixel in an RGBA buffer is grayscale (`R == G == B`).
#[inline]
#[allow(dead_code)]
pub(crate) fn rgba_is_grey(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4)
        .all(|px| px[3] == 0 || (px[0] == px[1] && px[1] == px[2]))
}

/// Feed little-endian `f32` bytes into `fold`, vectorising optional scene-local rounding through
/// `scratch` when no separate score planes are attached.
#[allow(dead_code)]
pub(crate) fn add_f32_le_bytes_to_fold(
    fold: &mut Fold<f32>,
    raw: &[u8],
    round: Option<SceneRounding>,
    score_vals: Option<&[f32]>,
    integer: bool,
    scratch: &mut Vec<f32>,
) {
    match (score_vals, round) {
        (Some(score), Some(r)) => {
            fold.add_with_score_planes(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| r.apply_to(f32::from_le_bytes(c))),
                score,
                integer,
            );
        }
        (Some(score), None) => {
            fold.add_with_score_planes(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c)),
                score,
                integer,
            );
        }
        (None, Some(r)) => {
            // A pass of its own vectorises; inside the fold's loop it cost about 4%.
            scratch.clear();
            scratch.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| r.apply_to(f32::from_le_bytes(c))),
            );
            fold.add(scratch.iter().copied(), integer);
        }
        (None, None) => {
            fold.add_le_bytes(raw, integer);
        }
    }
}

/// Feed little-endian `f64` bytes into `fold`, applying optional scene-local rounding.
#[allow(dead_code)]
pub(crate) fn add_f64_le_bytes_to_fold(
    fold: &mut Fold<f64>,
    raw: &[u8],
    round: Option<SceneRounding>,
    integer: bool,
    scratch: &mut Vec<f64>,
) {
    match round {
        Some(r) => {
            scratch.clear();
            scratch.extend(
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| r.apply(f64::from_le_bytes(c))),
            );
            fold.add(scratch.iter().copied(), integer);
        }
        None => {
            fold.add(
                raw.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)),
                integer,
            );
        }
    }
}

/// Decode `expected_samples` little-endian `f64` (or widened `f32`) values, applying `round`.
#[allow(dead_code)]
pub(crate) fn decode_f64_or_f32_samples(
    bytes: &[u8],
    expected_samples: usize,
    round: Option<SceneRounding>,
) -> Option<Vec<f64>> {
    if bytes.len() == expected_samples * 8 {
        Some(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    let v = f64::from_le_bytes(*c);
                    round.map_or(v, |r| r.apply(v))
                })
                .collect(),
        )
    } else if bytes.len() == expected_samples * 4 {
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| {
                    let v = f32::from_le_bytes(*c);
                    f64::from(round.map_or(v, |r| r.apply_to(v)))
                })
                .collect(),
        )
    } else {
        None
    }
}

fn push_f64_iter_to_fold(
    fold: &mut Fold<f64>,
    iter: impl Iterator<Item = f64>,
    score_vals: Option<&[f64]>,
    reads_whole: bool,
) -> bool {
    match score_vals {
        Some(s) => fold.add_with_score_planes(iter, s, reads_whole),
        None => fold.add(iter, reads_whole),
    }
    fold.is_done()
}

/// Feed `expected_samples` little-endian `f64` (or widened `f32`) bytes into an `f64` [`Fold`],
/// returning `fold.is_done()` (`false` if the buffer length did not match).
#[allow(dead_code)]
pub(crate) fn feed_f64_or_widened_f32_to_fold(
    fold: &mut Fold<f64>,
    bytes: &[u8],
    expected_samples: usize,
    round: Option<SceneRounding>,
    score_vals: Option<&[f64]>,
    reads_whole: bool,
) -> bool {
    if bytes.len() == expected_samples * 8 {
        push_f64_iter_to_fold(
            fold,
            bytes.as_chunks::<8>().0.iter().map(|c| {
                let v = f64::from_le_bytes(*c);
                round.map_or(v, |r| r.apply(v))
            }),
            score_vals,
            reads_whole,
        )
    } else if bytes.len() == expected_samples * 4 {
        push_f64_iter_to_fold(
            fold,
            bytes.as_chunks::<4>().0.iter().map(|c| {
                let v = f32::from_le_bytes(*c);
                f64::from(round.map_or(v, |r| r.apply_to(v)))
            }),
            score_vals,
            reads_whole,
        )
    } else {
        false
    }
}

/// Unified typed (`f32` or `f64`) pixel-selection fold state backed by [`FoldStep`], tracking
/// associative [`DtypeRule`] promotion and scene count across `composite_ops` and `render_ops`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct MosaicFoldState {
    fold_f32: Option<FoldStep<f32>>,
    fold_f64: Option<FoldStep<f64>>,
    taken: usize,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(dead_code)]
impl MosaicFoldState {
    #[inline]
    pub(crate) fn new() -> Self {
        Self { fold_f32: None, fold_f64: None, taken: 0 }
    }

    #[inline]
    pub(crate) fn widest_sample_type(&self) -> Option<SampleType> {
        self.fold_f64
            .as_ref()
            .map(FoldStep::widest_sample_type)
            .or_else(|| self.fold_f32.as_ref().map(FoldStep::widest_sample_type))
    }

    #[inline]
    pub(crate) fn has_f32(&self) -> bool {
        self.fold_f32.is_some()
    }

    #[inline]
    pub(crate) fn has_f64(&self) -> bool {
        self.fold_f64.is_some()
    }

    #[inline]
    pub(crate) fn is_done(&self) -> bool {
        self.fold_f32.as_ref().is_some_and(FoldStep::is_done)
            || self.fold_f64.as_ref().is_some_and(FoldStep::is_done)
    }

    pub(crate) fn push_raw(
        &mut self,
        use_f64: bool,
        expected_f64_nb: usize,
        p: &RawSceneFoldParams<'_>,
    ) -> Result<bool, TilerError> {
        if use_f64 {
            push_raw_f64_scene_to_fold(&mut self.fold_f64, &mut self.taken, expected_f64_nb, p)
        } else {
            push_raw_f32_scene_to_fold(&mut self.fold_f32, &mut self.taken, p)
        }
    }

    pub(crate) fn try_gpu_composite<S: CogBlockStore>(
        &self,
        tiler: &TilerContext<S>,
        out_w: u32,
        out_h: u32,
    ) -> Option<Selected<f32>> {
        self.fold_f32
            .as_ref()
            .and_then(|s| s.fold_ref().try_gpu_composite(tiler, out_w, out_h))
    }

    pub(crate) fn finish_f32(
        self,
        gpu_selected: Option<Selected<f32>>,
        default_bands: usize,
        n_px: usize,
        empty_fill: f32,
    ) -> Selected<f32> {
        gpu_selected
            .or_else(|| self.fold_f32.and_then(|s| s.into_closed().into_parts().0.finish()))
            .unwrap_or_else(|| Selected {
                bands: default_bands,
                values: vec![empty_fill; default_bands * n_px],
            })
    }

    pub(crate) fn finish_f64(
        self,
        default_bands: usize,
        n_px: usize,
        empty_fill: f64,
    ) -> Selected<f64> {
        self.fold_f64
            .and_then(|s| s.into_closed().into_parts().0.finish())
            .unwrap_or_else(|| Selected {
                bands: default_bands,
                values: vec![empty_fill; default_bands * n_px],
            })
    }
}

/// Promote a single-band or RGB style to all physical data bands when a `by_last_band` selection is
/// requested without explicit `bidx`, expression, or algorithm.
#[inline]
#[allow(dead_code)]
pub(crate) fn promote_by_last_band_style(
    style: &mut RenderStyle,
    method: Selection,
    bidx_empty: bool,
    has_expr: bool,
    has_algorithm: bool,
    cogs: &[std::sync::Arc<cogzilla_io::OpenedCog>],
) {
    if method.by_last_band()
        && bidx_empty
        && !has_expr
        && !has_algorithm
        && matches!(style, RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. } | RenderStyle::MultiBand { .. })
    {
        let bands_1based = match cogs {
            [cog] => crate::zonal_native::select_default_bands(cog.index.full_res(), None),
            _ => (1..=cogs.len().min(u16::MAX as usize) as u16).collect(),
        };
        if bands_1based.len() >= 2 {
            *style = RenderStyle::MultiBand { bands_1based };
        }
    }
}

/// Resolve the `absent` nodata sentinel for a scene from an explicit override or a COG header.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
#[allow(dead_code)]
pub(crate) fn scene_absent_f64(nodata_override: Option<f64>, cog: &OpenedCog) -> f64 {
    nodata_override
        .or(cog.index.nodata_f64)
        .or_else(|| cog.index.nodata.map(f64::from))
        .unwrap_or(0.0)
}

/// Resolve the typed `.npy` [`SampleType`] for `f64` mosaic outputs.
#[inline]
#[allow(dead_code)]
pub(crate) fn resolve_f64_npy_sample_type(
    method: Selection,
    scene_count: usize,
    force_float64: bool,
    widest: Option<SampleType>,
) -> SampleType {
    match method {
        Selection::Count => {
            if scene_count <= 255 {
                SampleType::Uint8
            } else {
                SampleType::Uint16
            }
        }
        Selection::Stdev => SampleType::Float64,
        Selection::Iqr => SampleType::Float32,
        _ if force_float64 => SampleType::Float64,
        _ => widest.unwrap_or(SampleType::Float64),
    }
}

/// Encode an `f64` CHW buffer as either `OutputFormat::NpyF64` (typed) or raw `f64` LE bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_f64_raw_or_npy(
    values: &[f64],
    bands: usize,
    width: usize,
    height: usize,
    fmt: OutputFormat,
    kind: SampleType,
    absent_fill: Option<f64>,
    return_mask: bool,
) -> Bytes {
    encode_f64_raw_or_npy_with_alpha(values, bands, width, height, fmt, kind, absent_fill, None, return_mask)
}

/// Like [`encode_f64_raw_or_npy`], optionally carrying a continuous `0.0..=255.0` alpha plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_f64_raw_or_npy_with_alpha(
    values: &[f64],
    bands: usize,
    width: usize,
    height: usize,
    fmt: OutputFormat,
    kind: SampleType,
    absent_fill: Option<f64>,
    alpha_mask: Option<&[f32]>,
    return_mask: bool,
) -> Bytes {
    if matches!(fmt, OutputFormat::NpyF64) {
        cogzilla_kernel::encode_npy_typed_f64_with_alpha(
            values,
            bands,
            height,
            width,
            kind,
            absent_fill,
            alpha_mask,
            return_mask,
            |v| v,
        )
    } else {
        crate::encode::f64_slice_to_le_bytes(values)
    }
}

/// Encode an `f32` CHW buffer as either `OutputFormat::Npy` or raw `f32` LE bytes,
/// optionally carrying a continuous `0.0..=255.0` alpha plane when `fmt == OutputFormat::Npy`.
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) fn encode_f32_raw_or_npy(
    values: &[f32],
    bands: usize,
    width: u32,
    height: u32,
    fmt: OutputFormat,
    alpha_mask: Option<&[f32]>,
    return_mask: bool,
) -> Bytes {
    let raw = crate::encode::f32_slice_to_le_bytes(values);
    if matches!(fmt, OutputFormat::Npy) {
        cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(raw, bands, height, width, alpha_mask, return_mask)
    } else {
        raw
    }
}

/// Encode an RGBA buffer using the GPU backend when available, falling back to CPU encoding.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(dead_code)]
pub(crate) fn encode_rgba_with_gpu_fallback<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    width: usize,
    height: usize,
    rgba: &[u8],
    fmt: OutputFormat,
    return_mask: bool,
) -> Bytes {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    if let Some(gpu) = tiler.accelerated() {
        return gpu.encode_rgba_output(width, height, rgba, fmt, return_mask);
    }
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let _ = tiler;
    crate::encode::encode_rgba_output(width, height, rgba, fmt, return_mask)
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
        // Seeding with resolved Int32 must not inject a synthetic Int32 into the associative bitset
        // (otherwise a later Float32 scene would promote to Float64 instead of Float32).
        let open = OpenFold::new(fold, s1_rule.resolve().unwrap(), s1_rule);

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
        assert_eq!(first_st, SampleType::Int32);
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
        assert!(t.observe_render(Err::<(), _>(crate::error::TilerError::NotFound("oob".into())), &s, false).unwrap().is_none());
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

    #[test]
    fn first_accumulator_distinguishes_filled_from_opaque_and_validates_len() {
        let mut acc = super::FirstAccumulator::rgba(2);
        assert!(!acc.is_complete());
        assert!(!acc.is_all_opaque());
        assert!(acc.has_unfilled());

        // Length mismatch returns false and does not claim pixels.
        assert!(!acc.push_rgba(&[1, 2, 3, 255]));
        assert!(!acc.is_complete());
        assert!(acc.has_unfilled());

        // Pixel 0 claimed with partial alpha (128), pixel 1 transparent (0).
        assert!(acc.push_rgba(&[10, 20, 30, 128, 0, 0, 0, 0]));
        assert!(!acc.is_complete());
        assert!(!acc.is_all_opaque());
        assert!(acc.has_unfilled());

        // Second scene fills pixel 1 with alpha=255; pixel 0 stays owned by scene 1 (alpha=128).
        assert!(acc.push_rgba(&[99, 99, 99, 255, 40, 50, 60, 255]));
        assert!(acc.is_complete());
        assert!(!acc.has_unfilled());
        assert!(!acc.is_all_opaque());

        let (rgba, filled, opaque) = acc.into_rgba();
        assert_eq!(filled, 2);
        assert_eq!(opaque, 1);
        assert_eq!(&rgba[0..4], &[10, 20, 30, 128]);
        assert_eq!(&rgba[4..8], &[40, 50, 60, 255]);
        assert!(!super::rgba_is_all_opaque(&rgba));
    }

    #[test]
    fn band_permutation_is_not_mistaken_for_identity() {
        let perm_style = crate::plan::RenderStyle::MultiBand {
            bands_1based: vec![1, 3, 2],
        };
        let perm_req = crate::cog::BandRequest::MultiBand {
            bands_1based: vec![1, 3, 2],
        };
        assert!(!super::style_is_full_identity_bands(&perm_style, 3));
        assert!(!super::band_request_is_full_identity(&perm_req, 3));
    }

    #[test]
    fn f64_or_widened_f32_preserves_whole_scene_tuple_and_precision() {
        // 1. FirstAccumulator::f64 claims the whole-scene tuple when any band is non-NaN.
        let mut acc = super::FirstAccumulator::f64(2, Some(2));
        let s1: Vec<u8> = [f64::NAN, f64::NAN, 1_000_000_000_001.0f64, f64::NAN]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        acc.push_f64_or_widened_f32_bytes(&s1, None);
        assert!(!acc.is_complete());
        let s2: Vec<u8> = [50.0f32, 7.0, 60.0, 8.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        acc.push_f64_or_widened_f32_bytes(&s2, None);
        assert!(acc.is_complete());
        let (nb, vals, _, filled, _) = acc.into_f64(2);
        assert_eq!((nb, filled), (2, 2));
        assert!(vals[0].is_nan());
        assert_eq!(vals[2], 1_000_000_000_001.0);
        assert_eq!(vals[1], 7.0);
        assert_eq!(vals[3], 8.0);

        // 2. feed_f64_or_widened_f32_to_fold preserves f64 precision and accepts widened f32.
        let mut fold = Fold::<f64>::try_new(Selection::First, 1, 2, None).unwrap();
        let f64_scene: Vec<u8> = [1_000_000_000_001.0f64, f64::NAN]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        assert!(!super::feed_f64_or_widened_f32_to_fold(&mut fold, &f64_scene, 2, None, None, false));
        let f32_scene: Vec<u8> = [99.0f32, 7.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert!(super::feed_f64_or_widened_f32_to_fold(&mut fold, &f32_scene, 2, None, None, false));
        let sel = fold.finish().unwrap();
        assert_eq!(sel.values, vec![1_000_000_000_001.0, 7.0]);
    }

    #[test]
    fn first_accumulator_preserves_continuous_npy_alpha_across_scenes() {
        // Front scene: pixel 0 transparent hole (alpha=0), pixel 1 semi-transparent (alpha=128),
        // pixel 2 low alpha (alpha=1), pixel 3 opaque (alpha=255).
        let front_vals = [0.0f32, 1000.0, 2000.0, 3000.0];
        let front_alpha = [0.0f32, 128.0, 1.0, 255.0];
        let front_npy = super::encode_f32_raw_or_npy(
            &front_vals,
            1,
            2,
            2,
            cogzilla_kernel::OutputFormat::Npy,
            Some(&front_alpha),
            true,
        );
        // Rear scene fills pixel 0 with value 5000 and continuous alpha 64.
        let rear_vals = [5000.0f32, 9999.0, 9999.0, 9999.0];
        let rear_alpha = [64.0f32, 255.0, 255.0, 255.0];
        let rear_npy = super::encode_f32_raw_or_npy(
            &rear_vals,
            1,
            2,
            2,
            cogzilla_kernel::OutputFormat::Npy,
            Some(&rear_alpha),
            true,
        );

        let mut acc = super::FirstAccumulator::f32(4, None);
        let mut alpha_out = vec![0.0f32; 4];
        assert!(acc.push_f32_npy_with_alpha(&front_npy, 2, 2, &mut alpha_out));
        assert!(acc.has_unfilled());
        assert!(acc.push_f32_npy_with_alpha(&rear_npy, 2, 2, &mut alpha_out));
        assert!(!acc.has_unfilled());

        let (nb, vals, _, filled) = acc.into_f32(1);
        assert_eq!((nb, filled), (1, 4));
        assert_eq!(vals, vec![5000.0, 1000.0, 2000.0, 3000.0]);
        assert_eq!(alpha_out, vec![64.0, 128.0, 1.0, 255.0]);

        let mut acc64 = super::FirstAccumulator::f64(4, None);
        let mut alpha64 = vec![0.0f32; 4];
        assert!(acc64.push_f32_npy_into_f64_with_alpha(&front_npy, 1, 2, 2, None, &mut alpha64).unwrap());
        assert!(acc64.has_unfilled());
        assert!(acc64.push_f32_npy_into_f64_with_alpha(&rear_npy, 1, 2, 2, None, &mut alpha64).unwrap());
        assert!(!acc64.has_unfilled());
        let (nb64, vals64, _, filled64, _) = acc64.into_f64(1);
        assert_eq!((nb64, filled64), (1, 4));
        assert_eq!(vals64, vec![5000.0, 1000.0, 2000.0, 3000.0]);
        assert_eq!(alpha64, vec![64.0, 128.0, 1.0, 255.0]);

        let encoded = super::encode_f64_raw_or_npy_with_alpha(
            &vals64,
            1,
            2,
            2,
            cogzilla_kernel::OutputFormat::NpyF64,
            cogzilla_raster::SampleType::Float32,
            None,
            Some(&alpha64),
            true,
        );
        let (_, start) = cogzilla_raster::f32_npy_shape(&encoded).unwrap();
        let body: Vec<f32> = encoded[start..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(&body[..4], &[5000.0, 1000.0, 2000.0, 3000.0]);
        assert_eq!(&body[4..], &[64.0, 128.0, 1.0, 255.0]);
    }
}
