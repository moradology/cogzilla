//! Consuming mosaic reduction state machine (SM-3: `OpenFold<T>` -> `ClosedFold<T>`),
//! unified `Selection::First` pixel accumulator ([`FirstCanvas`]), and unified
//! per-scene error/out-of-bounds tracker ([`SceneErrorTracker`]).
//!
//! Enforces by construction that once a pixel-selection reduction reaches completion (e.g.
//! `Selection::First` hits 100% pixel coverage), no further scenes can be pushed into the fold,
//! and tracks the promoted output [`SampleType`] associatively via [`DtypeRule`].

use bytes::Bytes;
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
use cogzilla_io::OpenedCog;
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::pixel_selection::{
    Fold, LastBandScore, LastBandScores, Sample, Selected, Selection,
};
use cogzilla_raster::{NumericEligibility, Opacity, SampleType};

use crate::array_type::{DtypeRule, SceneRounding};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::dispatch::{ExecutionReceipt, PathChoice};
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::{FloatPixel, composite_rgba_first, is_skippable_scene_error};
use crate::mosaic::gpu::FoldGpuExt;
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
use crate::mosaic::render_ops::{
    RawSceneFoldParams, push_raw_f32_scene_to_fold, push_raw_f64_scene_to_fold,
};
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
use crate::plan::RenderStyle;

#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
pub(super) fn validate_last_band_input(method: Selection, bands: usize) -> Result<(), TilerError> {
    if method.by_last_band() && bands < 2 {
        return Err(TilerError::BadRequest(
            "pixel_selection by the last band needs at least two bands in every scene".into(),
        ));
    }
    Ok(())
}

pub(super) fn inconsistent_last_band_layout(
    method: Selection,
    expected: usize,
    actual: usize,
) -> TilerError {
    TilerError::BadRequest(format!(
        "pixel_selection={} requires the same band layout in each scene (found {expected} and {actual} input bands); use bidx to select the same number of bands, with the score band last",
        method.name(),
    ))
}

/// Keep selected samples in the same integer representation as the COG bbox sampler.
pub(super) enum IntegerFold {
    Signed(Fold<Option<i64>>),
    Unsigned(Fold<Option<u64>>),
}

impl IntegerFold {
    pub(super) fn push(
        &mut self,
        scene: crate::exact_f64::ExactSamples,
        nodata: &cogzilla_tiff::CogIndex,
        nodata_override: Option<f64>,
    ) -> bool {
        use crate::exact_f64::ExactSamples;
        match (self, scene) {
            (Self::Signed(f), ExactSamples::Signed(v)) => {
                if f.method().by_last_band() {
                    let absent = nodata_override
                        .and_then(cogzilla_raster::exact_i64_from_f64)
                        .or(nodata.nodata_i64)
                        .or_else(|| {
                            nodata
                                .nodata_f64
                                .and_then(cogzilla_raster::exact_i64_from_f64)
                        });
                    f.add_last_band(v.into_iter(), true, Some(absent.unwrap_or(0)), None);
                    false
                } else {
                    f.add_pixels(&v, true)
                }
            }
            (Self::Unsigned(f), ExactSamples::Unsigned(v)) => {
                if f.method().by_last_band() {
                    let absent = nodata_override
                        .and_then(cogzilla_raster::exact_u64_from_f64)
                        .or(nodata.nodata_u64)
                        .or_else(|| {
                            nodata
                                .nodata_f64
                                .and_then(cogzilla_raster::exact_u64_from_f64)
                        });
                    f.add_last_band(v.into_iter(), true, Some(absent.unwrap_or(0)), None);
                    false
                } else {
                    f.add_pixels(&v, true)
                }
            }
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

    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    #[inline]
    fn widest_sample_type(&self) -> SampleType {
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

/// Exact comparison-band scores sampled in the source integer/float domain for `LastBandHigh`/`LastBandLow`.
pub(crate) struct SampledLastBand {
    pub(crate) values: Vec<Option<LastBandScore>>,
    pub(crate) absent: LastBandScore,
}

impl SampledLastBand {
    #[inline]
    pub(crate) fn borrowed(&self) -> LastBandScores<'_> {
        LastBandScores {
            values: &self.values,
            absent: self.absent,
        }
    }

    /// Extract exact last-band scores (and optionally an `f32` CHW payload slab when
    /// `build_f32_slab` is true) from [`crate::exact_f64::ExactSamples`] sampled over
    /// `band_count` bands of `pixels` each.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_exact_samples(
        samples: crate::exact_f64::ExactSamples,
        band_count: usize,
        pixels: usize,
        kind: SampleType,
        index: &cogzilla_tiff::CogIndex,
        nodata_override: Option<f64>,
        unscale: bool,
        resample: cogzilla_kernel::ResampleMode,
        build_f32_slab: bool,
    ) -> (Option<cogzilla_raster::AlignedF32Slab>, Self) {
        use crate::exact_f64::ExactSamples;
        let float_absent = nodata_override
            .or(index.nodata_f64)
            .or_else(|| index.nodata.map(f64::from))
            .unwrap_or(0.0);
        let skip = band_count.saturating_sub(1).saturating_mul(pixels);
        match samples {
            ExactSamples::Signed(values) => {
                let slab = build_f32_slab.then(|| {
                    let mut s = cogzilla_raster::AlignedF32Slab::new_uninit(values.len());
                    for (dst, &v) in s.as_mut_slice().iter_mut().zip(&values) {
                        *dst = v.map_or(f32::NAN, |x| x as f32);
                    }
                    s
                });
                let fill = nodata_override
                    .and_then(cogzilla_raster::exact_i64_from_f64)
                    .or(index.nodata_i64)
                    .or_else(|| cogzilla_raster::exact_i64_from_f64(float_absent))
                    .unwrap_or(0);
                let scores = values
                    .into_iter()
                    .skip(skip)
                    .map(|v| v.map(LastBandScore::Signed))
                    .collect();
                (
                    slab,
                    Self {
                        values: scores,
                        absent: LastBandScore::Signed(fill),
                    },
                )
            }
            ExactSamples::Unsigned(values) => {
                let slab = build_f32_slab.then(|| {
                    let mut s = cogzilla_raster::AlignedF32Slab::new_uninit(values.len());
                    for (dst, &v) in s.as_mut_slice().iter_mut().zip(&values) {
                        *dst = v.map_or(f32::NAN, |x| x as f32);
                    }
                    s
                });
                let fill = nodata_override
                    .and_then(cogzilla_raster::exact_u64_from_f64)
                    .or(index.nodata_u64)
                    .or_else(|| cogzilla_raster::exact_u64_from_f64(float_absent))
                    .unwrap_or(0);
                let scores = values
                    .into_iter()
                    .skip(skip)
                    .map(|v| v.map(LastBandScore::Unsigned))
                    .collect();
                (
                    slab,
                    Self {
                        values: scores,
                        absent: LastBandScore::Unsigned(fill),
                    },
                )
            }
            ExactSamples::Float(values) => {
                let slab = build_f32_slab.then(|| {
                    let mut s = cogzilla_raster::AlignedF32Slab::new_uninit(values.len());
                    for (dst, &v) in s.as_mut_slice().iter_mut().zip(&values) {
                        *dst = v as f32;
                    }
                    s
                });
                let round = SceneRounding::of(
                    !unscale && DtypeRule::of(kind).is_all_integer(),
                    kind,
                    resample,
                );
                let scores = values
                    .get(skip..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| {
                        (!v.is_nan())
                            .then(|| LastBandScore::Float(round.map_or(v, |r| r.apply_to(v))))
                    })
                    .collect();
                (
                    slab,
                    Self {
                        values: scores,
                        absent: LastBandScore::Float(float_absent),
                    },
                )
            }
        }
    }
}

/// Sealed mosaic fold that can only be consumed by [`ClosedFold::finish_cpu`] or
/// [`ClosedFold::finish_with_backend`]. No scenes may be pushed and no mutable [`Fold<T>`] escapes (#3354).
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
        Self {
            fold,
            first_st,
            dtype_rule,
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
    #[cfg(any(
        test,
        all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
    ))]
    pub(crate) fn push_scene(
        mut self,
        samples: impl Iterator<Item = T>,
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold.add(samples, integer);
        self.into_step()
    }
}

impl OpenFold<f32> {
    pub(crate) fn push_f32_scene_slice(
        mut self,
        samples: &[f32],
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<f32> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold.add_f32_slice(samples, integer);
        self.into_step()
    }
}

impl<T: Sample> OpenFold<T> {
    pub(crate) fn push_last_band_scene(
        mut self,
        samples: impl Iterator<Item = T>,
        scene_rule: DtypeRule,
        integer: bool,
        absent: T,
        exact_scores: Option<cogzilla_kernel::pixel_selection::LastBandScores<'_>>,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold
            .add_last_band(samples, integer, absent, exact_scores);
        FoldStep::Continue(self)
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
        self.fold
            .add_with_score_planes(samples, score_planes, integer);
        self.into_step()
    }

    /// Push one scene's post-expression samples together with separate per-band pre-expression
    /// `score_planes` slices (avoiding flattening), uncollapsed [`DtypeRule`] bitset, and
    /// integer-source flag.
    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(crate) fn push_scene_with_score_slices<P: AsRef<[T]>>(
        mut self,
        samples: impl Iterator<Item = T>,
        score_planes: &[P],
        scene_rule: DtypeRule,
        integer: bool,
    ) -> FoldStep<T> {
        self.dtype_rule = self.dtype_rule.merge(scene_rule);
        self.fold
            .add_with_score_slices(samples, score_planes, integer);
        self.into_step()
    }

    #[inline]
    fn into_step(self) -> FoldStep<T> {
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
    /// Finalize on CPU, returning `(Selected<T>, first_st, widest_st)`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn finish_cpu(self) -> Option<(Selected<T>, SampleType, SampleType)> {
        let Self {
            fold,
            first_st,
            widest_st,
        } = self;
        fold.finish().map(|sel| (sel, first_st, widest_st))
    }

    /// Finalize on CPU, returning `(Option<Selected<T>>, first_st, widest_st)`.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Option<(Selected<T>, SampleType, SampleType)> {
        self.finish_cpu()
    }
}

impl ClosedFold<f32> {
    /// Finalize on GPU when eligible, otherwise fall back to CPU inside the sealed transition.
    /// Returns `(Option<Selected<f32>>, first_st, widest_st, gpu_used)`.
    pub(crate) fn finish_with_backend<S: CogBlockStore>(
        self,
        tiler: &TilerContext<S>,
        width: u32,
        height: u32,
        offload_cpu: bool,
    ) -> (Option<Selected<f32>>, SampleType, SampleType, bool) {
        let Self {
            fold,
            first_st,
            widest_st,
        } = self;
        if let Some(gpu_sel) = fold.try_gpu_composite(tiler, width, height) {
            (Some(gpu_sel), first_st, widest_st, true)
        } else {
            let sel = crate::cog::block_in_place_if_multithread(offload_cpu, move || fold.finish());
            (sel, first_st, widest_st, false)
        }
    }
}

/// NaNs in the canvas are still open to later scenes. The per-pixel mask
/// records the first contributor for alpha and terrain fill only.
#[cfg_attr(test, derive(Clone))]
pub(crate) struct FirstAccumulator<T> {
    bands: Option<usize>,
    buf: Vec<T>,
    filled_mask: Vec<bool>,
    filled_samples: usize,
    filled: usize,
}

impl<T: FloatPixel> FirstAccumulator<T> {
    fn new(n_px: usize, bands: Option<usize>) -> Self {
        Self {
            bands,
            buf: vec![T::NAN; bands.unwrap_or(0).saturating_mul(n_px)],
            filled_mask: vec![false; n_px],
            filled_samples: 0,
            filled: 0,
        }
    }

    /// Validate the entire scene before binding the first accepted band count.
    /// Read eligibility in source precision, then widen/round only the winning samples.
    fn push<S: FloatPixel>(
        &mut self,
        raw: &[u8],
        bands: usize,
        alpha: Option<&[[u8; 4]]>,
        mut alpha_out: Option<&mut [f32]>,
        prepare: impl Fn(T) -> T,
    ) -> Result<bool, TilerError>
    where
        T: From<S>,
    {
        let n = self.filled_mask.len();
        if n == 0
            || bands == 0
            || self.bands.is_some_and(|b| b != bands)
            || bands.checked_mul(n).and_then(|s| s.checked_mul(S::BYTES)) != Some(raw.len())
            || alpha.is_some_and(|a| a.len() != n)
            || alpha_out.as_ref().is_some_and(|a| a.len() != n)
        {
            return Ok(false);
        }
        if self.bands.is_none() {
            self.buf.resize(bands * n, T::NAN);
            self.bands = Some(bands);
        }
        let probe = crate::work::current_cancel_probe();
        for start in (0..n).step_by(crate::work::CANCEL_BLOCK_PIXELS) {
            probe.check()?;
            for i in start..(start + crate::work::CANCEL_BLOCK_PIXELS).min(n) {
                let a = alpha.map_or(255.0, |values| f32::from_le_bytes(values[i]));
                if !Opacity::F32(&[a]).is_positive(0) {
                    continue;
                }
                for b in 0..bands {
                    let at = b * n + i;
                    if self.buf[at].eligible(NumericEligibility::NonNan) {
                        continue;
                    }
                    let value = S::read_le(raw, at);
                    if !value.eligible(NumericEligibility::NonNan) {
                        continue;
                    }
                    self.buf[at] = prepare(T::from(value));
                    self.filled_samples += 1;
                    if !self.filled_mask[i] {
                        if let Some(out) = alpha_out.as_deref_mut() {
                            out[i] = a;
                        }
                        self.filled_mask[i] = true;
                        self.filled += 1;
                    }
                }
            }
        }
        Ok(true)
    }

    fn finish(mut self, default_bands: usize) -> (usize, Vec<T>, Vec<bool>, usize) {
        let bands = self.bands.unwrap_or(default_bands);
        if self.bands.is_none() {
            self.buf
                .resize(bands.saturating_mul(self.filled_mask.len()), T::NAN);
        }
        (bands, self.buf, self.filled_mask, self.filled)
    }
}

impl FirstAccumulator<f64> {
    fn push_wide<S: FloatPixel>(
        &mut self,
        raw: &[u8],
        bands: usize,
        round: Option<SceneRounding>,
        alpha: Option<&[[u8; 4]]>,
        alpha_out: Option<&mut [f32]>,
    ) -> Result<bool, TilerError>
    where
        f64: From<S>,
    {
        match round {
            Some(r) => self.push::<S>(raw, bands, alpha, alpha_out, |v| r.apply(v)),
            None => self.push::<S>(raw, bands, alpha, alpha_out, |v| v),
        }
    }
}

/// Raw tile passed from a scene renderer to the mosaic fold.
#[derive(Debug, PartialEq)]
pub(crate) enum SceneRaster {
    Empty,
    Rgba(Bytes),
    F32 { bands: usize, data: Bytes },
    F64 { bands: usize, data: Bytes },
}

impl SceneRaster {
    pub(crate) fn classify(
        bytes: Bytes,
        requested: OutputFormat,
        receipt: ExecutionReceipt,
        n_px: usize,
        expected_bands: usize,
    ) -> Option<Self> {
        if receipt.path == PathChoice::SynthesizedEmpty {
            return Some(Self::Empty);
        }
        if n_px == 0 {
            return None;
        }
        if requested == OutputFormat::RawRgba {
            return (bytes.len() == n_px.checked_mul(4)?).then_some(Self::Rgba(bytes));
        }
        if expected_bands == 0 {
            return None;
        }
        // RawF64 can fall back to f32. The requested band count disambiguates
        // two f32 planes from a single f64 plane.
        let samples = n_px.checked_mul(expected_bands)?;
        match requested {
            OutputFormat::RawF64 if samples.checked_mul(8) == Some(bytes.len()) => {
                Some(Self::F64 {
                    bands: expected_bands,
                    data: bytes,
                })
            }
            OutputFormat::RawF32 | OutputFormat::RawF64
                if samples.checked_mul(4) == Some(bytes.len()) =>
            {
                Some(Self::F32 {
                    bands: expected_bands,
                    data: bytes,
                })
            }
            _ => None,
        }
    }
}

/// Runtime dispatch for RGBA and the two floating-point canvases.
#[cfg_attr(test, derive(Clone))]
pub(crate) enum FirstCanvas {
    Rgba {
        buf: Vec<u8>,
        filled: usize,
        opaque: usize,
        n_px: usize,
    },
    F32(FirstAccumulator<f32>),
    F64(FirstAccumulator<f64>, DtypeRule),
}

#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
struct AlphaScene<'a> {
    bands: usize,
    data: &'a [u8],
    alpha: &'a [[u8; 4]],
}

#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
fn parse_f32_npy_with_alpha(raw: &[u8], h: usize, w: usize) -> Option<AlphaScene<'_>> {
    let (shape, start) = cogzilla_raster::f32_npy_shape(raw)?;
    let [planes, nh, nw] = shape[..] else {
        return None;
    };
    let plane_bytes = h.checked_mul(w)?.checked_mul(4)?;
    let body = raw.get(start..)?;
    if (nh, nw) != (h, w) || planes < 2 || body.len() != planes.checked_mul(plane_bytes)? {
        return None;
    }
    let (data, alpha) = body.split_at(body.len() - plane_bytes);
    Some(AlphaScene {
        bands: planes - 1,
        data,
        alpha: alpha.as_chunks::<4>().0,
    })
}

impl FirstCanvas {
    #[inline]
    pub(crate) fn rgba(n_px: usize) -> Self {
        Self::Rgba {
            buf: vec![0u8; n_px.saturating_mul(4)],
            filled: 0,
            opaque: 0,
            n_px,
        }
    }

    pub(crate) fn f32(n_px: usize, bands: Option<usize>) -> Self {
        Self::F32(FirstAccumulator::new(n_px, bands))
    }

    pub(crate) fn f64(n_px: usize, bands: Option<usize>) -> Self {
        Self::F64(FirstAccumulator::new(n_px, bands), DtypeRule::empty())
    }

    /// Partially transparent RGBA pixels count as filled for early exit.
    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Rgba { filled, n_px, .. } => filled >= n_px,
            Self::F32(a) => a.bands.is_some() && a.filled_samples == a.buf.len(),
            Self::F64(a, _) => a.bands.is_some() && a.filled_samples == a.buf.len(),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_all_opaque(&self) -> bool {
        match self {
            Self::Rgba { opaque, n_px, .. } => opaque >= n_px,
            _ => self.is_complete(),
        }
    }

    #[cfg(any(
        test,
        all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
    ))]
    pub(crate) fn has_unfilled(&self) -> bool {
        !self.is_complete()
    }

    pub(crate) fn merge_dtype(&mut self, rule: DtypeRule) {
        if let Self::F64(_, dtype_rule) = self {
            *dtype_rule = dtype_rule.merge(rule);
        }
    }

    /// Composite one RGBA scene onto the canvas.
    ///
    /// Returns `true` if `scene_rgba` had the expected byte length and was composited, or `false`
    /// on length mismatch. Callers must query [`Self::is_complete`] or `is_all_opaque`
    /// separately for coverage/early-exit decisions.
    #[inline]
    pub(crate) fn push_rgba(&mut self, scene_rgba: &[u8]) -> bool {
        let Self::Rgba {
            buf,
            filled,
            opaque,
            n_px,
        } = self
        else {
            debug_assert!(false, "push_rgba on non-Rgba FirstCanvas");
            return false;
        };
        if scene_rgba.len() != n_px.saturating_mul(4) {
            return false;
        }
        composite_rgba_first(buf, scene_rgba, filled, opaque);
        true
    }

    pub(crate) fn push_f32_bytes(&mut self, raw: &[u8]) -> Result<bool, TilerError> {
        let Self::F32(acc) = self else {
            return Ok(false);
        };
        let Some(stride) = acc.filled_mask.len().checked_mul(4) else {
            return Ok(false);
        };
        let Some(bands) = raw.len().checked_div(stride) else {
            return Ok(false);
        };
        acc.push::<f32>(raw, bands, None, None, |v| v)
    }

    #[cfg(any(
        test,
        all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
    ))]
    pub(crate) fn push_f32_npy_with_alpha(
        &mut self,
        raw: &[u8],
        h: usize,
        w: usize,
        alpha_out: &mut [f32],
    ) -> Result<bool, TilerError> {
        let Self::F32(acc) = self else {
            return Ok(false);
        };
        let Some(scene) = parse_f32_npy_with_alpha(raw, h, w) else {
            return Ok(false);
        };
        acc.push::<f32>(
            scene.data,
            scene.bands,
            Some(scene.alpha),
            Some(alpha_out),
            |v| v,
        )
    }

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

    pub(crate) fn push_f64_bytes_exact_with_alpha(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: Option<&mut [f32]>,
    ) -> Result<bool, TilerError> {
        let Self::F64(acc, _) = self else {
            return Ok(false);
        };
        let bands = expected_nb.max(1);
        crate::buffer::ChwShape::new(bands, h, w).validate_byte_len(8, raw.len())?;
        acc.push_wide::<f64>(raw, bands, round, None, alpha_out)
    }

    /// A malformed companion rejects this scene. Only an explicitly raw scene is opaque.
    #[allow(clippy::too_many_arguments)]
    #[cfg(any(
        test,
        all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
    ))]
    pub(crate) fn push_f64_bytes_with_npy_alpha(
        &mut self,
        raw: &[u8],
        alpha_npy: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: &mut [f32],
    ) -> Result<bool, TilerError> {
        let Self::F64(acc, _) = self else {
            return Ok(false);
        };
        let Some(scene) = parse_f32_npy_with_alpha(alpha_npy, h, w) else {
            return Ok(false);
        };
        if scene.bands != expected_nb.max(1) {
            return Ok(false);
        }
        crate::buffer::ChwShape::new(scene.bands, h, w).validate_byte_len(8, raw.len())?;
        acc.push_wide::<f64>(raw, scene.bands, round, Some(scene.alpha), Some(alpha_out))
    }

    #[cfg(any(
        test,
        all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
    ))]
    pub(crate) fn push_f32_npy_into_f64_with_alpha(
        &mut self,
        raw: &[u8],
        expected_nb: usize,
        h: usize,
        w: usize,
        round: Option<SceneRounding>,
        alpha_out: &mut [f32],
    ) -> Result<bool, TilerError> {
        let Self::F64(acc, _) = self else {
            return Ok(false);
        };
        let Some(scene) = parse_f32_npy_with_alpha(raw, h, w) else {
            return Ok(false);
        };
        if scene.bands != expected_nb.max(1) {
            return Ok(false);
        }
        acc.push_wide::<f32>(
            scene.data,
            scene.bands,
            round,
            Some(scene.alpha),
            Some(alpha_out),
        )
    }

    /// Empty scenes and incompatible layouts leave the canvas untouched.
    pub(crate) fn push_scene(
        &mut self,
        s: &SceneRaster,
        round: Option<SceneRounding>,
    ) -> Result<bool, TilerError> {
        match (self, s) {
            (canvas @ Self::Rgba { .. }, SceneRaster::Rgba(data)) => Ok(canvas.push_rgba(data)),
            (Self::F32(acc), SceneRaster::F32 { bands, data }) => {
                acc.push::<f32>(data, *bands, None, None, |v| v)
            }
            (Self::F64(acc, _), SceneRaster::F32 { bands, data }) => {
                acc.push_wide::<f32>(data, *bands, round, None, None)
            }
            (Self::F64(acc, _), SceneRaster::F64 { bands, data }) => {
                acc.push_wide::<f64>(data, *bands, round, None, None)
            }
            _ => Ok(false),
        }
    }

    #[inline]
    pub(crate) fn into_rgba(self) -> (Vec<u8>, usize, usize) {
        match self {
            Self::Rgba {
                buf,
                filled,
                opaque,
                ..
            } => (buf, filled, opaque),
            _ => panic!("into_rgba on non-Rgba FirstCanvas"),
        }
    }

    pub(crate) fn into_f32(self, default_bands: usize) -> (usize, Vec<f32>, Vec<bool>, usize) {
        let Self::F32(acc) = self else {
            panic!("into_f32 on non-F32 FirstCanvas")
        };
        acc.finish(default_bands)
    }

    pub(crate) fn into_f64(
        self,
        default_bands: usize,
    ) -> (usize, Vec<f64>, Vec<bool>, usize, Option<SampleType>) {
        let Self::F64(acc, dtype_rule) = self else {
            panic!("into_f64 on non-F64 FirstCanvas")
        };
        let (nb, buf, mask, filled) = acc.finish(default_bands);
        (nb, buf, mask, filled, dtype_rule.resolve())
    }
}

/// Per-scene status/error/asset tracker distinguishing open-time `NotFound` (failure) from
/// render-time `NotFound` (out-of-bounds).
#[derive(Default)]
pub(crate) struct SceneErrorTracker {
    pub(crate) rendered_any: bool,
    pub(crate) saw_oob: bool,
    pub(crate) last_err: Option<TilerError>,
    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(super) used_assets: Vec<String>,
    pub(crate) failed_assets: Vec<String>,
}

impl SceneErrorTracker {
    #[inline]
    pub(crate) fn any_ok(&self) -> bool {
        self.rendered_any || self.saw_oob
    }

    pub(crate) fn record_open_error<U: AsRef<str>>(
        &mut self,
        scene: &[U],
        err: TilerError,
        tolerate_failure: bool,
        redact_urls: bool,
    ) -> Result<(), TilerError> {
        let err = match (err, scene.first()) {
            (TilerError::Io(io), Some(uri)) => asset_fetch_error(uri.as_ref(), io),
            (other, _) => other,
        };
        if tolerate_failure && is_skippable_scene_error(&err) {
            if redact_urls {
                self.failed_assets.extend(
                    scene
                        .iter()
                        .map(|u| cogzilla_io::redact_http_url(u.as_ref())),
                );
            } else {
                self.failed_assets
                    .extend(scene.iter().map(|u| u.as_ref().to_owned()));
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
        scene: &[impl AsRef<str>],
        tolerate_failure: bool,
    ) -> Result<Option<T>, TilerError> {
        match res {
            Ok(bytes) => {
                self.rendered_any = true;
                Ok(Some(bytes))
            }
            Err(e) => {
                self.record_render_error(e, scene, tolerate_failure)?;
                Ok(None)
            }
        }
    }

    pub(crate) fn record_render_error<U: AsRef<str>>(
        &mut self,
        err: TilerError,
        scene: &[U],
        tolerate_failure: bool,
    ) -> Result<(), TilerError> {
        match err {
            TilerError::NotFound(_) | TilerError::OutOfBounds(_) => self.saw_oob = true,
            e if tolerate_failure && is_skippable_scene_error(&e) => {
                self.failed_assets
                    .extend(scene.iter().map(|u| u.as_ref().to_owned()));
                self.last_err = Some(e);
            }
            e => return Err(e),
        }
        Ok(())
    }

    #[inline]
    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(super) fn merge(&mut self, other: Self) {
        self.rendered_any |= other.rendered_any;
        self.saw_oob |= other.saw_oob;
        if let Some(err) = other.last_err {
            self.last_err = Some(err);
        }
        self.used_assets.extend(other.used_assets);
        self.failed_assets.extend(other.failed_assets);
    }

    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(crate) fn check_temporal_window(&mut self) -> Result<(), TilerError> {
        if !self.rendered_any
            && let Some(err) = self.last_err.take()
        {
            return Err(err);
        }
        Ok(())
    }

    #[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
    pub(super) fn finish_temporal_window(
        mut self,
        window_idx: usize,
        failed_assets: &mut Vec<String>,
    ) -> Result<(), TilerError> {
        self.check_temporal_window()?;
        failed_assets.extend(
            self.failed_assets
                .into_iter()
                .map(|u| format!("t{}:{u}", window_idx + 1)),
        );
        Ok(())
    }
}

/// Whether a [`RenderStyle`] reads all `data_bands` in identity order `1..=data_bands`.
#[inline]
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
pub(crate) fn style_is_full_identity_bands(style: &RenderStyle, data_bands: u16) -> bool {
    style.direct_band_indices().is_some_and(|bands| {
        bands.len() == usize::from(data_bands) && bands.iter().copied().eq(1..=data_bands)
    })
}

/// Whether every pixel in an RGBA buffer is fully opaque (`alpha == 255`).
#[inline]
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
pub(crate) fn rgba_is_all_opaque(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4).all(|px| px[3] == 255)
}

/// Whether every non-transparent pixel in an RGBA buffer is grayscale (`R == G == B`).
#[inline]
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn rgba_is_grey(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4)
        .all(|px| px[3] == 0 || (px[0] == px[1] && px[1] == px[2]))
}

/// Apply scene rounding in source precision, before any widening.
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
#[inline]
pub(crate) fn scene_samples<T: FloatPixel + crate::array_type::RoundSample>(
    raw: &[u8],
    round: Option<SceneRounding>,
) -> impl Iterator<Item = T> {
    (0..raw.len() / T::BYTES).map(move |i| {
        let v = T::read_le(raw, i);
        round.map_or(v, |r| r.apply_to(v))
    })
}

/// Feed little-endian `f32` bytes into `fold`, vectorising optional scene-local rounding through
/// `scratch` when no separate score planes are attached.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn add_f32_le_bytes_to_fold(
    fold: &mut Fold<f32>,
    raw: &[u8],
    round: Option<SceneRounding>,
    score_vals: Option<&[f32]>,
    integer: bool,
    scratch: &mut Vec<f32>,
) {
    match (score_vals, round) {
        (Some(score), _) => fold.add_with_score_planes(scene_samples(raw, round), score, integer),
        (None, Some(_)) => {
            // A pass of its own vectorises; inside the fold's loop it cost about 4%.
            scratch.clear();
            scratch.extend(scene_samples::<f32>(raw, round));
            fold.add(scratch.iter().copied(), integer);
        }
        (None, None) => fold.add_le_bytes(raw, integer),
    }
}

/// Feed little-endian `f64` bytes into `fold`, applying optional scene-local rounding.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn add_f64_le_bytes_to_fold(
    fold: &mut Fold<f64>,
    raw: &[u8],
    round: Option<SceneRounding>,
    integer: bool,
    scratch: &mut Vec<f64>,
) {
    let values = scene_samples::<f64>(raw, round);
    if round.is_some() {
        scratch.clear();
        scratch.extend(values);
        fold.add(scratch.iter().copied(), integer);
    } else {
        fold.add(values, integer);
    }
}

/// Decode `expected_samples` little-endian `f64` (or widened `f32`) values, applying `round`.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn decode_f64_or_f32_samples(
    bytes: &[u8],
    expected_samples: usize,
    round: Option<SceneRounding>,
) -> Option<Vec<f64>> {
    if expected_samples.checked_mul(8) == Some(bytes.len()) {
        Some(scene_samples::<f64>(bytes, round).collect())
    } else if expected_samples.checked_mul(4) == Some(bytes.len()) {
        Some(scene_samples::<f32>(bytes, round).map(f64::from).collect())
    } else {
        None
    }
}

#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
fn push_f64_iter_to_fold(
    fold: &mut Fold<f64>,
    iter: impl Iterator<Item = f64>,
    score_vals: Option<&[f64]>,
    reads_whole: bool,
    absent: f64,
) -> bool {
    match score_vals {
        Some(s) => fold.add_with_score_planes(iter, s, reads_whole),
        None if fold.method().by_last_band() => fold.add_last_band(iter, reads_whole, absent, None),
        None => fold.add(iter, reads_whole),
    }
    fold.is_done()
}

/// Feed `expected_samples` little-endian `f64` (or widened `f32`) bytes into an `f64` [`Fold`],
/// returning `fold.is_done()` (`false` if the buffer length did not match).
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
pub(crate) fn feed_f64_or_widened_f32_to_fold(
    fold: &mut Fold<f64>,
    bytes: &[u8],
    expected_samples: usize,
    round: Option<SceneRounding>,
    score_vals: Option<&[f64]>,
    reads_whole: bool,
    absent: f64,
) -> bool {
    if expected_samples.checked_mul(8) == Some(bytes.len()) {
        push_f64_iter_to_fold(
            fold,
            scene_samples(bytes, round),
            score_vals,
            reads_whole,
            absent,
        )
    } else if expected_samples.checked_mul(4) == Some(bytes.len()) {
        push_f64_iter_to_fold(
            fold,
            scene_samples::<f32>(bytes, round).map(f64::from),
            score_vals,
            reads_whole,
            absent,
        )
    } else {
        false
    }
}

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
enum FoldLane {
    F32(Option<FoldStep<f32>>),
    F64(Option<FoldStep<f64>>),
}

/// Unified typed (`f32` or `f64`) pixel-selection fold state backed by [`FoldStep`], tracking
/// associative [`DtypeRule`] promotion and scene count across `composite_ops` and `render_ops`.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) struct MosaicFoldState {
    lane: FoldLane,
    taken: usize,
}

#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
impl MosaicFoldState {
    #[inline]
    pub(crate) fn new_f32() -> Self {
        Self {
            lane: FoldLane::F32(None),
            taken: 0,
        }
    }

    #[inline]
    pub(crate) fn new_f64() -> Self {
        Self {
            lane: FoldLane::F64(None),
            taken: 0,
        }
    }

    #[inline]
    pub(crate) fn widest_sample_type(&self) -> Option<SampleType> {
        match &self.lane {
            FoldLane::F32(step) => step.as_ref().map(FoldStep::widest_sample_type),
            FoldLane::F64(step) => step.as_ref().map(FoldStep::widest_sample_type),
        }
    }

    #[inline]
    pub(crate) fn is_done(&self) -> bool {
        match &self.lane {
            FoldLane::F32(step) => step.as_ref().is_some_and(FoldStep::is_done),
            FoldLane::F64(step) => step.as_ref().is_some_and(FoldStep::is_done),
        }
    }

    pub(crate) fn push_raw(
        &mut self,
        expected_f64_nb: usize,
        p: &RawSceneFoldParams<'_>,
    ) -> Result<bool, TilerError> {
        match &mut self.lane {
            FoldLane::F32(step) => push_raw_f32_scene_to_fold(step, &mut self.taken, p),
            FoldLane::F64(step) => {
                push_raw_f64_scene_to_fold(step, &mut self.taken, expected_f64_nb, p)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_f32<S: CogBlockStore>(
        self,
        tiler: &TilerContext<S>,
        out_w: u32,
        out_h: u32,
        offload_cpu: bool,
        default_bands: usize,
        n_px: usize,
        empty_fill: f32,
    ) -> (Selected<f32>, bool) {
        debug_assert!(
            matches!(self.lane, FoldLane::F32(_)),
            "finish_f32 called on F64 MosaicFoldState"
        );
        let (sel, gpu_used) = match self.lane {
            FoldLane::F32(Some(s)) => {
                let (sel, _, _, gpu_used) =
                    s.into_closed()
                        .finish_with_backend(tiler, out_w, out_h, offload_cpu);
                (sel, gpu_used)
            }
            FoldLane::F32(None) | FoldLane::F64(_) => (None, false),
        };
        (
            sel.unwrap_or_else(|| Selected {
                bands: default_bands,
                values: vec![empty_fill; default_bands * n_px],
            }),
            gpu_used,
        )
    }

    pub(crate) fn finish_f32_cpu(
        self,
        default_bands: usize,
        n_px: usize,
        empty_fill: f32,
    ) -> Selected<f32> {
        debug_assert!(
            matches!(self.lane, FoldLane::F32(_)),
            "finish_f32_cpu called on F64 MosaicFoldState"
        );
        match self.lane {
            FoldLane::F32(Some(s)) => s.into_closed().finish_cpu().map(|(sel, _, _)| sel),
            FoldLane::F32(None) | FoldLane::F64(_) => None,
        }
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
        debug_assert!(
            matches!(self.lane, FoldLane::F64(_)),
            "finish_f64 called on F32 MosaicFoldState"
        );
        match self.lane {
            FoldLane::F64(Some(s)) => s.into_closed().finish_cpu().map(|(sel, _, _)| sel),
            FoldLane::F64(None) | FoldLane::F32(_) => None,
        }
        .unwrap_or_else(|| Selected {
            bands: default_bands,
            values: vec![empty_fill; default_bands * n_px],
        })
    }
}

/// Promote a single-band or RGB style to all physical data bands when a `by_last_band` selection is
/// requested without explicit `bidx`, expression, or algorithm.
#[inline]
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(super) fn promote_by_last_band_style(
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
        && style.direct_band_indices().is_some()
    {
        let bands_1based = match cogs {
            [cog] => crate::cog_reader::select_default_bands(cog.index.full_res(), None),
            _ => (1..=cogs.len().min(u16::MAX as usize) as u16).collect(),
        };
        *style = RenderStyle::MultiBand { bands_1based };
    }
}

/// Resolve the `absent` nodata sentinel for a scene from an explicit override or a COG header.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[inline]
pub(crate) fn scene_absent_f64(nodata_override: Option<f64>, cog: &OpenedCog) -> f64 {
    nodata_override
        .or(cog.index.nodata_f64)
        .or_else(|| cog.index.nodata.map(f64::from))
        .unwrap_or(0.0)
}

/// Dtype imposed by a selection before the route's source-dtype fallback.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn selection_sample_type(method: Selection) -> Option<SampleType> {
    match method {
        Selection::Count => Some(SampleType::Uint8),
        s if s.is_dispersion() => Some(SampleType::Float64),
        _ => None,
    }
}

/// Resolve the typed `.npy` [`SampleType`] for `f64` mosaic outputs.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
#[inline]
pub(super) fn resolve_f64_npy_sample_type(
    method: Selection,
    scene_count: usize,
    force_float64: bool,
    widest: Option<SampleType>,
) -> SampleType {
    match method {
        Selection::Count if scene_count > 255 => SampleType::Uint16,
        Selection::Iqr => SampleType::Float32,
        _ => selection_sample_type(method).unwrap_or(if force_float64 {
            SampleType::Float64
        } else {
            widest.unwrap_or(SampleType::Float64)
        }),
    }
}

/// Encode an `f64` CHW buffer as typed NPY with optional continuous alpha or raw LE bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_f64_raw_or_npy_with_alpha(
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
#[cfg(any(
    test,
    all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32"))
))]
pub(super) fn encode_f32_raw_or_npy(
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
        cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
            raw,
            bands,
            height,
            width,
            alpha_mask,
            return_mask,
        )
    } else {
        raw
    }
}

/// Encode an RGBA buffer using the GPU backend when available, falling back to CPU encoding.
#[cfg(all(feature = "native-io", feature = "zonal", not(target_arch = "wasm32")))]
pub(super) fn encode_rgba_with_gpu_fallback<S: CogBlockStore>(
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
mod tests;
