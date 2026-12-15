//! rio-tiler's pixel selection methods.
//!
//! A mosaic is made from every scene's values for the tile. `first` needs no arithmetic
//! and stops when the tile is full, so where the renderer can composite colours itself it
//! stays on that fast path; here it is one method among the others, which read all the
//! scenes. Each value of each band is decided on its own, as rio-tiler does on masked
//! arrays (`rio_tiler/mosaic/methods/defaults.py`):
//!
//! - `first` keeps the first valid value;
//! - `highest` and `lowest` keep the largest or smallest valid value;
//! - `mean`, `median` and `stdev` are numpy's over the valid values, the first two cast
//!   back to the source's type, which for integers drops the fraction;
//! - `count` is how many scenes had a value, as one band that is valid everywhere;
//! - `lastbandlow` and `lastbandhigh` take a scene's values where its last band is below
//!   or above the one kept, and leave that band out of the result.
//!
//! A value is not valid when the scene has no data there, which the renderer writes as NaN.

/// Validation or memory-budget error returned by [`Fold`] configuration and guard checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct PixelSelectionError(pub String);

/// A pixel selection method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    First,
    Highest,
    Lowest,
    Mean,
    Median,
    Stdev,
    Count,
    LastBandLow,
    LastBandHigh,
    Percentile(u8),
    Iqr,
    Medoid,
    QualityHigh,
    QualityLow,
}

impl std::fmt::Display for Selection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

impl std::str::FromStr for Selection {
    type Err = PixelSelectionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let lower = trimmed.to_ascii_lowercase();
        let normalized = if lower == "std" {
            "stdev"
        } else {
            lower.as_str()
        };
        Self::parse(normalized).ok_or_else(|| {
            PixelSelectionError(format!(
                "unknown pixel selection method '{trimmed}' (expected one of: first, highest, lowest, mean, median, stdev, count, lastbandlow, lastbandhigh, iqr, medoid, quality_high, quality_low, or p1..p99)"
            ))
        })
    }
}

impl Selection {
    /// The methods by TiTiler's names plus cogzilla's cloud-resistant percentile/IQR,
    /// multi-band medoid, and streaming quality-score extensions.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "first" => Self::First,
            "lastbandlow" => Self::LastBandLow,
            "lastbandhigh" => Self::LastBandHigh,
            "highest" => Self::Highest,
            "lowest" => Self::Lowest,
            "mean" => Self::Mean,
            "median" | "p50" | "percentile_50" => Self::Median,
            "stdev" => Self::Stdev,
            "count" => Self::Count,
            "iqr" => Self::Iqr,
            "medoid" => Self::Medoid,
            "quality_high" | "qualityhigh" => Self::QualityHigh,
            "quality_low" | "qualitylow" => Self::QualityLow,
            other => {
                let digits = other
                    .strip_prefix("percentile_")
                    .or_else(|| other.strip_prefix('p'))?;
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let p: u8 = digits.parse().ok()?;
                if !(1..=99).contains(&p) {
                    return None;
                }
                Self::Percentile(p)
            }
        })
    }

    /// Canonical lowercase query name (used in dynamic error messages and diagnostics).
    pub fn name(self) -> std::borrow::Cow<'static, str> {
        use std::borrow::Cow;
        match self {
            Self::First => Cow::Borrowed("first"),
            Self::Highest => Cow::Borrowed("highest"),
            Self::Lowest => Cow::Borrowed("lowest"),
            Self::Mean => Cow::Borrowed("mean"),
            Self::Median => Cow::Borrowed("median"),
            Self::Stdev => Cow::Borrowed("stdev"),
            Self::Count => Cow::Borrowed("count"),
            Self::LastBandLow => Cow::Borrowed("lastbandlow"),
            Self::LastBandHigh => Cow::Borrowed("lastbandhigh"),
            Self::Percentile(p) => Cow::Owned(format!("p{p}")),
            Self::Iqr => Cow::Borrowed("iqr"),
            Self::Medoid => Cow::Borrowed("medoid"),
            Self::QualityHigh => Cow::Borrowed("quality_high"),
            Self::QualityLow => Cow::Borrowed("quality_low"),
        }
    }

    /// Whether the method decides by the last band, which it then leaves out.
    pub fn by_last_band(self) -> bool {
        matches!(self, Self::LastBandLow | Self::LastBandHigh)
    }

    /// Whether the GPU mosaic path can composite this method (mirrors the GPU wire mapping).
    /// Last-band and quality-score methods are CPU-only.
    pub const fn gpu_capable(self) -> bool {
        match self {
            Self::First
            | Self::Highest
            | Self::Lowest
            | Self::Mean
            | Self::Median
            | Self::Stdev
            | Self::Count
            | Self::Percentile(_)
            | Self::Iqr
            | Self::Medoid => true,
            Self::LastBandLow | Self::LastBandHigh | Self::QualityHigh | Self::QualityLow => false,
        }
    }

    /// Whether the method requires an explicit quality score formula (`quality_expr`).
    pub const fn requires_quality_expr(self) -> bool {
        matches!(self, Self::QualityHigh | Self::QualityLow)
    }

    /// Whether a quality score formula (`quality_expr`) may accompany this selection method.
    pub const fn accepts_quality_expr(self) -> bool {
        matches!(self, Self::QualityHigh | Self::QualityLow)
    }

    /// Whether the method buffers all scene planes in memory before finishing (`State::All`).
    pub const fn holds_scenes(self) -> bool {
        matches!(
            self,
            Self::Median | Self::Percentile(_) | Self::Iqr | Self::Medoid
        )
    }

    /// Whether the method truncates floating averages/quantiles back to whole numbers on integer inputs.
    pub const fn truncates_integers(self) -> bool {
        matches!(self, Self::Mean | Self::Median | Self::Percentile(_))
    }

    /// Whether the method measures spread/dispersion and always produces floating-point output.
    pub const fn is_dispersion(self) -> bool {
        matches!(self, Self::Stdev | Self::Iqr)
    }

    /// Whether default custom LUTs from source files should be skipped unless explicitly supplied.
    pub const fn skips_custom_lut(self) -> bool {
        matches!(self, Self::Count | Self::Stdev | Self::Iqr)
    }
}

/// A last-band comparison value, independent of the output sample representation.
#[derive(Clone, Copy, Debug)]
pub enum LastBandScore {
    /// An untransformed signed integer score.
    Signed(i64),
    /// An untransformed unsigned integer score.
    Unsigned(u64),
    /// A floating-point or transformed score.
    Float(f64),
}

impl LastBandScore {
    fn is_nan(self) -> bool {
        matches!(self, Self::Float(value) if value.is_nan())
    }

    fn compare(self, other: Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering;
        fn compare_int_float(integer: i128, float: f64) -> Option<Ordering> {
            if float.is_nan() {
                return None;
            }
            if float >= i128::MAX as f64 {
                return Some(Ordering::Less);
            }
            if float < i128::MIN as f64 {
                return Some(Ordering::Greater);
            }
            Some(integer.cmp(&(float as i128)).then_with(|| {
                0.0f64
                    .partial_cmp(&float.fract())
                    .unwrap_or(Ordering::Equal)
            }))
        }
        let integer = |score| match score {
            Self::Signed(v) => i128::from(v),
            Self::Unsigned(v) => i128::from(v),
            Self::Float(_) => unreachable!(),
        };
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(&b),
            (a, Self::Float(b)) => compare_int_float(integer(a), b),
            (Self::Float(a), b) => compare_int_float(integer(b), a).map(Ordering::reverse),
            (a, b) => Some(integer(a).cmp(&integer(b))),
        }
    }
}

/// The independently sampled score plane and the source scene's comparison value for nodata.
#[derive(Clone, Copy, Debug)]
pub struct LastBandScores<'a> {
    pub values: &'a [Option<LastBandScore>],
    pub absent: LastBandScore,
}

/// A value a selection is worked out over: `f32` for pictures, `f64` for statistics.
pub trait Sample: Copy + PartialOrd {
    const NAN: Self;
    const ZERO: Self;
    const ONE: Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    /// Interpolate whole-number samples with a weight in hundredths.
    fn integer_lerp(self, hi: Self, weight: u8) -> Self {
        let (a, b) = (self.to_f64(), hi.to_f64());
        if weight == 0 {
            return Self::from_f64(a.trunc());
        }
        // Preserve fractional resampled values and floats outside the integer sample range.
        if a.fract() != 0.0 || b.fract() != 0.0 || a.abs().max(b.abs()) > u64::MAX as f64 {
            return Self::from_f64(lerp_finite(a, b, f64::from(weight) / 100.0).trunc());
        }
        Self::from_f64(weighted_integer(a as i128, b as i128, weight) as f64)
    }
    fn last_band_score(self) -> LastBandScore {
        LastBandScore::Float(self.to_f64())
    }
    fn total_order(a: &Self, b: &Self) -> std::cmp::Ordering;
    fn add(self, other: Self) -> Self;
    fn distance_from_midpoint(self, lo: Self, hi: Self) -> f64 {
        self.to_f64() - lo.to_f64().midpoint(hi.to_f64())
    }
}

macro_rules! sample {
    ($t:ty) => {
        impl Sample for $t {
            const NAN: Self = <$t>::NAN;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
            fn to_f64(self) -> f64 {
                f64::from(self)
            }
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            fn total_order(a: &Self, b: &Self) -> std::cmp::Ordering {
                a.total_cmp(b)
            }
            fn add(self, other: Self) -> Self {
                self + other
            }
        }
    };
}
sample!(f32);
sample!(f64);

// Typed NPY selections use None for a missing sample. Values go through f64 only
// for operations that compute a score or a statistic.
macro_rules! integer_sample {
    ($t:ty, $score:ident) => {
        impl Sample for Option<$t> {
            const NAN: Self = None;
            const ZERO: Self = Some(0);
            const ONE: Self = Some(1);
            fn is_nan(self) -> bool {
                self.is_none()
            }
            fn is_finite(self) -> bool {
                self.is_some()
            }
            fn to_f64(self) -> f64 {
                self.map_or(f64::NAN, |v| v as f64)
            }
            fn from_f64(v: f64) -> Self {
                v.is_finite().then_some(v as $t)
            }
            fn total_order(a: &Self, b: &Self) -> std::cmp::Ordering {
                a.cmp(b)
            }
            fn add(self, other: Self) -> Self {
                Some(self?.saturating_add(other?))
            }
            fn integer_lerp(self, hi: Self, weight: u8) -> Self {
                Some(weighted_integer(i128::from(self?), i128::from(hi?), weight) as $t)
            }
            fn last_band_score(self) -> LastBandScore {
                self.map_or(LastBandScore::Float(f64::NAN), LastBandScore::$score)
            }
            fn distance_from_midpoint(self, lo: Self, hi: Self) -> f64 {
                // Center exact integers before converting the distance for the medoid score.
                let (Some(v), Some(lo), Some(hi)) = (self, lo, hi) else {
                    return f64::NAN;
                };
                (2 * i128::from(v) - i128::from(lo) - i128::from(hi)) as f64 * 0.5
            }
        }
    };
}
integer_sample!(i64, Signed);
integer_sample!(u64, Unsigned);

/// Band-major values, NaN where no scene had one.
#[derive(Debug, Clone, PartialEq)]
pub struct Selected<T = f32> {
    pub bands: usize,
    pub values: Vec<T>,
}

/// A pixel selection being worked out, one scene at a time. Only `median`, percentiles,
/// `iqr`, and `medoid` retain scenes in memory; all other methods keep a running state.
pub struct Fold<T = f32> {
    method: Selection,
    bands: usize,
    pixels: usize,
    integer: bool,
    scenes: usize,
    /// What a last band holds where it has no data: see [`Fold::absent_as`].
    absent: T,
    state: State<T>,
}

impl<T> std::fmt::Debug for Fold<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fold")
            .field("method", &self.method)
            .field("bands", &self.bands)
            .field("pixels", &self.pixels)
            .field("scenes", &self.scenes)
            .finish_non_exhaustive()
    }
}

enum State<T> {
    /// `first`, `highest`, and `lowest`: the value kept so far.
    Kept(Vec<T>),
    /// Each retained data sample has its own score because band masks can differ.
    LastBand {
        kept: Vec<T>,
        scores: Vec<LastBandScore>,
    },
    /// `quality_high` and `quality_low`: full scene tuple for the highest/lowest
    /// quality score seen so far at each pixel (`scores` initialized to `f64::NAN`),
    /// together with the validated scalar quality-score program and the number of
    /// input bands `program` indexes (normally `bands`, or raw scene bands when an
    /// expression transforms the output planes before folding).
    #[cfg(feature = "expr-vm")]
    Scored {
        kept: Vec<T>,
        scores: Vec<f64>,
        program: crate::point_expr::NumexprProgram,
        score_bands: usize,
    },
    /// `mean` and `stdev`: the sum, the sum of squared distances from the mean and how many
    /// values went into them.
    Moments {
        anchor: Vec<f64>,
        sum: Vec<f64>,
        squares: Vec<f64>,
        count: Vec<u32>,
    },
    /// `median`, percentiles, `iqr`, and `medoid`: every scene's values, scene after scene.
    All(Vec<Vec<T>>),
    /// `count`: how many scenes had a value in the first band.
    Count(Vec<T>),
}

impl Fold<f32> {
    /// Take one scene as the renderer writes it: little-endian `f32`, band after band.
    ///
    /// `integer` says whether this scene's samples are whole numbers; once any non-integer scene
    /// is added, the fold preserves fractional results for the remainder of the reduction.
    pub fn add_le_bytes(&mut self, scene: &[u8], integer: bool) {
        debug_assert_eq!(scene.len(), self.bands * self.pixels * 4);
        self.add(
            scene
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])),
            integer,
        );
    }

    /// Take one contiguous `f32` scene slice (`bands * pixels`, band-major, `NaN` = nodata),
    /// fast-pathing `First` / `Lowest` / `Highest` with first-scene `copy_from_slice` and
    /// 4-wide `wasm32` `simd128` branchless selection, and borrowing `scene` without an
    /// intermediate `Vec<f32>` allocation on `Scored`.
    pub fn add_f32_slice(&mut self, scene: &[f32], integer: bool) {
        if self.method.by_last_band() {
            self.add_last_band(scene.iter().copied(), integer, self.absent, None);
            return;
        }
        match &mut self.state {
            State::Kept(kept) => {
                let first_scene = self.scenes == 0;
                self.scenes += 1;
                self.integer &= integer;
                let n = kept.len().min(scene.len());
                let kept = &mut kept[..n];
                let scene = &scene[..n];
                if first_scene {
                    kept.copy_from_slice(scene);
                    return;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    #[inline(always)]
                    fn fold_kept_simd128<const MODE: u8>(kept: &mut [f32], scene: &[f32]) -> usize {
                        use core::arch::wasm32::*;
                        let n = kept.len();
                        let k_ptr = kept.as_mut_ptr();
                        let s_ptr = scene.as_ptr();
                        let mut i = 0usize;
                        while i + 4 <= n {
                            // SAFETY: `i + 4 <= n == kept.len() == scene.len()`.
                            unsafe {
                                let k = v128_load(k_ptr.add(i) as *const v128);
                                let s = v128_load(s_ptr.add(i) as *const v128);
                                let take_s = match MODE {
                                    1 => v128_or(f32x4_ne(k, k), f32x4_lt(s, k)),
                                    2 => v128_or(f32x4_ne(k, k), f32x4_gt(s, k)),
                                    _ => f32x4_ne(k, k),
                                };
                                v128_store(k_ptr.add(i) as *mut v128, v128_bitselect(s, k, take_s));
                            }
                            i += 4;
                        }
                        i
                    }
                    let i = match self.method {
                        Selection::Lowest => fold_kept_simd128::<1>(kept, scene),
                        Selection::Highest => fold_kept_simd128::<2>(kept, scene),
                        _ => fold_kept_simd128::<0>(kept, scene),
                    };
                    for (k, &v) in kept[i..].iter_mut().zip(&scene[i..]) {
                        let beyond = match self.method {
                            Selection::Highest => v > *k,
                            Selection::Lowest => v < *k,
                            _ => false,
                        };
                        if k.is_nan() || (!v.is_nan() && beyond) {
                            *k = v;
                        }
                    }
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    match self.method {
                        Selection::Lowest => {
                            for (k, &v) in kept.iter_mut().zip(scene) {
                                if k.is_nan() || v < *k {
                                    *k = v;
                                }
                            }
                        }
                        Selection::Highest => {
                            for (k, &v) in kept.iter_mut().zip(scene) {
                                if k.is_nan() || v > *k {
                                    *k = v;
                                }
                            }
                        }
                        _ => {
                            for (k, &v) in kept.iter_mut().zip(scene) {
                                if k.is_nan() {
                                    *k = v;
                                }
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "expr-vm")]
            State::Scored {
                kept,
                scores,
                program,
                score_bands,
            } => {
                self.scenes += 1;
                self.integer &= integer;
                if scene.len() < kept.len() || *score_bands != self.bands {
                    return;
                }
                let scene = &scene[..kept.len()];
                Self::score_and_keep(
                    self.method != Selection::QualityLow,
                    self.pixels,
                    self.bands,
                    *score_bands,
                    scene,
                    scene,
                    kept,
                    scores,
                    program,
                );
            }
            _ => self.add(scene.iter().copied(), integer),
        }
    }
}

impl<T: Sample> Fold<T> {
    /// Construct a validated [`Fold`] for any [`Selection`] method, including
    /// `quality_high` / `quality_low` which require a single scalar `quality_expr`.
    ///
    /// Integer truncation for `mean`, `median`, and percentiles is tracked per pushed scene:
    /// it applies only when every added scene reports `integer = true` (`iqr`, `stdev`,
    /// `medoid`, and quality selectors always preserve exact/float values).
    pub fn try_new(
        method: Selection,
        bands: usize,
        pixels: usize,
        quality_expr: Option<&str>,
    ) -> Result<Self, PixelSelectionError> {
        Self::try_new_with_score_bands(method, bands, bands, pixels, quality_expr)
    }

    /// Construct a validated [`Fold`] where `quality_expr` (for `quality_high` / `quality_low`)
    /// indexes `score_bands` separate raw scene bands while the fold accumulates `bands` output
    /// planes. For non-quality methods `score_bands` is ignored.
    pub fn try_new_with_score_bands(
        method: Selection,
        bands: usize,
        score_bands: usize,
        pixels: usize,
        quality_expr: Option<&str>,
    ) -> Result<Self, PixelSelectionError> {
        let quality_expr = quality_expr.map(str::trim).filter(|s| !s.is_empty());
        let len = bands * pixels;
        let state = match method {
            Selection::QualityHigh | Selection::QualityLow => {
                #[cfg(feature = "expr-vm")]
                {
                    let Some(expr_str) = quality_expr else {
                        return Err(PixelSelectionError(format!(
                            "pixel_selection={} requires ?quality_expr=...",
                            method.name()
                        )));
                    };
                    let program = crate::point_expr::NumexprProgram::parse(expr_str, score_bands)
                        .map_err(|e| PixelSelectionError(e.to_string()))?;
                    if program.outputs().len() != 1 {
                        return Err(PixelSelectionError(
                            "quality_expr must evaluate to a single scalar expression".into(),
                        ));
                    }
                    State::Scored {
                        kept: vec![T::NAN; len],
                        scores: vec![f64::NAN; pixels],
                        program,
                        score_bands,
                    }
                }
                #[cfg(not(feature = "expr-vm"))]
                {
                    let _ = (score_bands, len);
                    return Err(PixelSelectionError(format!(
                        "pixel_selection={} requires the `expr-vm` feature",
                        method.name()
                    )));
                }
            }
            _ => {
                if quality_expr.is_some() {
                    return Err(PixelSelectionError(format!(
                        "quality_expr requires pixel_selection=quality_high or quality_low (got {})",
                        method.name()
                    )));
                }
                match method {
                    Selection::First | Selection::Highest | Selection::Lowest => {
                        State::Kept(vec![T::NAN; len])
                    }
                    Selection::LastBandLow | Selection::LastBandHigh => State::LastBand {
                        kept: vec![T::NAN; len.saturating_sub(pixels)],
                        scores: vec![LastBandScore::Float(f64::NAN); len.saturating_sub(pixels)],
                    },
                    Selection::Mean => State::Moments {
                        anchor: Vec::new(),
                        sum: vec![0.0; len],
                        squares: Vec::new(),
                        count: vec![0; len],
                    },
                    Selection::Stdev => State::Moments {
                        anchor: vec![0.0; len],
                        sum: vec![0.0; len],
                        squares: vec![0.0; len],
                        count: vec![0; len],
                    },
                    Selection::Median
                    | Selection::Percentile(_)
                    | Selection::Iqr
                    | Selection::Medoid => State::All(Vec::new()),
                    Selection::Count => State::Count(vec![T::ZERO; pixels]),
                    Selection::QualityHigh | Selection::QualityLow => unreachable!(),
                }
            }
        };
        Ok(Self {
            method,
            bands,
            pixels,
            integer: true,
            scenes: 0,
            absent: T::ZERO,
            state,
        })
    }

    /// The number a last band holds where it has no data, which the last-band methods
    /// compare by: the raster's own no-data value, zero in most, or the one the request
    /// named in its place.
    pub fn absent_as(mut self, value: T) -> Self {
        self.absent = value;
        self
    }

    /// How many bands each scene must bring.
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// How many raw input bands `quality_expr` expects per scene (`bands` for non-scored folds).
    pub fn score_bands(&self) -> usize {
        match &self.state {
            #[cfg(feature = "expr-vm")]
            State::Scored { score_bands, .. } => *score_bands,
            _ => self.bands,
        }
    }

    /// Selection method configured for this fold.
    pub fn method(&self) -> Selection {
        self.method
    }

    /// Number of pixels per band in this fold.
    pub fn pixels(&self) -> usize {
        self.pixels
    }

    /// The bytes `scenes` scenes would be held in, for methods that retain all scenes (`State::All`).
    pub fn held_bytes(method: Selection, scenes: usize, bands: usize, pixels: usize) -> usize {
        if method.holds_scenes() {
            scenes.saturating_mul(bands * pixels * std::mem::size_of::<T>())
        } else {
            0
        }
    }

    /// The bytes the method works in whatever the number of scenes: a value kept, or a sum,
    /// a sum of squares and a count, for each value of each band.
    pub fn working_bytes(method: Selection, bands: usize, pixels: usize) -> usize {
        let each = match method {
            Selection::Mean => std::mem::size_of::<f64>() + std::mem::size_of::<u32>(),
            Selection::Stdev => 3 * std::mem::size_of::<f64>() + std::mem::size_of::<u32>(),
            Selection::Median | Selection::Percentile(_) | Selection::Iqr | Selection::Medoid => 0,
            Selection::QualityHigh | Selection::QualityLow => {
                return bands
                    .saturating_mul(pixels)
                    .saturating_mul(std::mem::size_of::<T>())
                    .saturating_add(pixels.saturating_mul(std::mem::size_of::<f64>()));
            }
            Selection::LastBandHigh | Selection::LastBandLow => {
                return bands
                    .saturating_sub(1)
                    .saturating_mul(pixels)
                    .saturating_mul(
                        std::mem::size_of::<T>() + std::mem::size_of::<LastBandScore>(),
                    );
            }
            Selection::Count => return pixels.saturating_mul(std::mem::size_of::<T>()),
            _ => std::mem::size_of::<T>(),
        };
        bands.saturating_mul(pixels).saturating_mul(each)
    }

    pub fn check_working_limit(
        method: Selection,
        bands: usize,
        pixels: usize,
        limit_bytes: usize,
        context_hint: &str,
    ) -> Result<(), PixelSelectionError> {
        if Self::working_bytes(method, bands, pixels) > limit_bytes {
            return Err(PixelSelectionError(format!(
                "pixel_selection working buffer exceeds memory budget ({} MiB limit); reduce {context_hint}",
                limit_bytes / (1024 * 1024)
            )));
        }
        Ok(())
    }

    pub fn check_held_limit(
        method: Selection,
        scenes: usize,
        bands: usize,
        pixels: usize,
        limit_bytes: usize,
        context_hint: &str,
    ) -> Result<(), PixelSelectionError> {
        if Self::held_bytes(method, scenes, bands, pixels) > limit_bytes {
            return Err(PixelSelectionError(format!(
                "pixel_selection={} exceeds memory budget ({} MiB limit); reduce {context_hint}",
                method.name(),
                limit_bytes / (1024 * 1024)
            )));
        }
        Ok(())
    }

    /// Add a last-band scene with its own nodata score and optional independently sampled scores.
    pub fn add_last_band(
        &mut self,
        scene: impl Iterator<Item = T>,
        integer: bool,
        absent: T,
        exact_scores: Option<LastBandScores<'_>>,
    ) {
        let State::LastBand { kept, scores } = &mut self.state else {
            return;
        };
        let len = self.bands * self.pixels;
        let scene: Vec<T> = scene.take(len).collect();
        if scene.len() != len || exact_scores.is_some_and(|v| v.values.len() != self.pixels) {
            return;
        }
        self.scenes += 1;
        self.integer &= integer;
        let last = kept.len();
        let order = if self.method == Selection::LastBandHigh {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Less
        };
        for (pixel, &sample) in scene[last..].iter().enumerate() {
            let score = match exact_scores {
                Some(exact) => exact.values[pixel].unwrap_or(exact.absent),
                None => (if sample.is_nan() { absent } else { sample }).last_band_score(),
            };
            for index in (pixel..last).step_by(self.pixels) {
                if !scene[index].is_nan()
                    && (kept[index].is_nan()
                        || match score.compare(scores[index]) {
                            Some(cmp) => cmp == order,
                            None => scores[index].is_nan() && !score.is_nan(),
                        })
                {
                    kept[index] = scene[index];
                    scores[index] = score;
                }
            }
        }
    }

    /// Take one scene: `bands * pixels` values, band after band, NaN where it has no data.
    ///
    /// `integer` says whether this scene's samples are whole numbers; once any non-integer scene
    /// is added, the fold preserves fractional results for the remainder of the reduction.
    pub fn add(&mut self, scene: impl Iterator<Item = T>, integer: bool) {
        if self.method.by_last_band() {
            self.add_last_band(scene, integer, self.absent, None);
            return;
        }
        self.scenes += 1;
        self.integer &= integer;
        match &mut self.state {
            State::LastBand { .. } => unreachable!("last-band scenes use add_last_band"),
            State::Kept(kept) => {
                let method = self.method;
                for (kept, v) in kept.iter_mut().zip(scene) {
                    // Take the scene's value where nothing is kept yet, or where it is a
                    // valid value beyond the one kept.
                    let beyond = match method {
                        Selection::Highest => v > *kept,
                        Selection::Lowest => v < *kept,
                        _ => false,
                    };
                    if kept.is_nan() || (!v.is_nan() && beyond) {
                        *kept = v;
                    }
                }
            }
            #[cfg(feature = "expr-vm")]
            State::Scored {
                kept,
                scores,
                program,
                score_bands,
            } => {
                let high = self.method != Selection::QualityLow;
                let pixels = self.pixels;
                let bands = self.bands;
                let scene: Vec<T> = scene.take(kept.len()).collect();
                if scene.len() != kept.len() || *score_bands != bands {
                    return;
                }
                Self::score_and_keep(
                    high,
                    pixels,
                    bands,
                    *score_bands,
                    &scene,
                    &scene,
                    kept,
                    scores,
                    program,
                );
            }
            State::Moments {
                anchor,
                sum,
                squares,
                count,
            } => {
                let track_sq = !squares.is_empty();
                for (i, v) in scene.enumerate().take(sum.len()) {
                    if !v.is_nan() {
                        let mut v = v.to_f64();
                        if track_sq {
                            if count[i] == 0 && v.is_finite() {
                                anchor[i] = v;
                            }
                            v -= anchor[i];
                        }
                        // The squared distances are kept, not the squares: the squares of
                        // large values that sit close together lose the spread between them.
                        if track_sq && count[i] > 0 {
                            let before = v - sum[i] / f64::from(count[i]);
                            let after = v - (sum[i] + v) / f64::from(count[i] + 1);
                            squares[i] += before * after;
                        }
                        sum[i] += v;
                        count[i] += 1;
                    }
                }
            }
            State::All(all) => {
                let len = self.bands * self.pixels;
                let mut held: Vec<T> = scene.take(len).collect();
                held.resize(len, T::NAN);
                all.push(held);
            }
            State::Count(counts) => {
                // rio-tiler keeps the first band's counts.
                for (n, v) in counts.iter_mut().zip(scene) {
                    if !v.is_nan() {
                        *n = n.add(T::ONE);
                    }
                }
            }
        }
    }

    /// Take one scene whose `quality_expr` is evaluated on separate `score_scene` planes
    /// (`score_bands * pixels`, band-major) while `scene` (`bands * pixels`) provides the
    /// output values kept for winning pixels. For non-quality methods this delegates to
    /// [`Fold::add`].
    pub fn add_with_score_planes(
        &mut self,
        scene: impl Iterator<Item = T>,
        score_scene: &[T],
        integer: bool,
    ) {
        #[cfg(not(feature = "expr-vm"))]
        let _ = score_scene;
        match &mut self.state {
            #[cfg(feature = "expr-vm")]
            State::Scored {
                kept,
                scores,
                program,
                score_bands,
            } => {
                self.scenes += 1;
                self.integer &= integer;
                let high = self.method != Selection::QualityLow;
                let pixels = self.pixels;
                let bands = self.bands;
                let scene: Vec<T> = scene.take(kept.len()).collect();
                if scene.len() != kept.len() || score_scene.len() != *score_bands * pixels {
                    return;
                }
                Self::score_and_keep(
                    high,
                    pixels,
                    bands,
                    *score_bands,
                    &scene,
                    score_scene,
                    kept,
                    scores,
                    program,
                );
            }
            _ => self.add(scene, integer),
        }
    }

    /// Take one scene whose `quality_expr` is evaluated on separate per-band `score_planes`
    /// (`score_bands` slices of length `pixels` each) without flattening them into a contiguous
    /// buffer, while `scene` (`bands * pixels`) provides the output values kept for winning
    /// pixels. For non-quality methods this delegates to [`Fold::add`].
    pub fn add_with_score_slices<P: AsRef<[T]>>(
        &mut self,
        scene: impl Iterator<Item = T>,
        score_planes: &[P],
        integer: bool,
    ) {
        #[cfg(not(feature = "expr-vm"))]
        let _ = score_planes;
        match &mut self.state {
            #[cfg(feature = "expr-vm")]
            State::Scored {
                kept,
                scores,
                program,
                score_bands,
            } => {
                self.scenes += 1;
                self.integer &= integer;
                let high = self.method != Selection::QualityLow;
                let pixels = self.pixels;
                let bands = self.bands;
                let scene: Vec<T> = scene.take(kept.len()).collect();
                if scene.len() != kept.len()
                    || score_planes.len() != *score_bands
                    || score_planes.iter().any(|p| p.as_ref().len() != pixels)
                {
                    return;
                }
                Self::score_and_keep_with(
                    high,
                    pixels,
                    bands,
                    *score_bands,
                    &scene,
                    |b, i| score_planes[b].as_ref()[i],
                    kept,
                    scores,
                    program,
                );
            }
            _ => self.add(scene, integer),
        }
    }

    #[cfg(feature = "expr-vm")]
    #[allow(clippy::too_many_arguments)]
    fn score_and_keep(
        high: bool,
        pixels: usize,
        bands: usize,
        score_bands: usize,
        scene: &[T],
        score_scene: &[T],
        kept: &mut [T],
        scores: &mut [f64],
        program: &crate::point_expr::NumexprProgram,
    ) {
        Self::score_and_keep_with(
            high,
            pixels,
            bands,
            score_bands,
            scene,
            |b, i| score_scene[b * pixels + i],
            kept,
            scores,
            program,
        );
    }

    #[cfg(feature = "expr-vm")]
    #[allow(clippy::too_many_arguments)]
    fn score_and_keep_with(
        high: bool,
        pixels: usize,
        bands: usize,
        score_bands: usize,
        scene: &[T],
        score_at: impl Fn(usize, usize) -> T,
        kept: &mut [T],
        scores: &mut [f64],
        program: &crate::point_expr::NumexprProgram,
    ) {
        let Some(output) = program.outputs().next() else {
            return;
        };
        let mut px_bands = vec![f64::NAN; score_bands];
        for i in 0..pixels {
            if (0..bands).all(|b| scene[b * pixels + i].is_nan()) {
                continue;
            }
            for (b, slot) in px_bands.iter_mut().enumerate() {
                let v = score_at(b, i);
                *slot = if v.is_nan() { f64::NAN } else { v.to_f64() };
            }
            let score = output.eval(&px_bands);
            if score.is_finite() {
                let better = scores[i].is_nan()
                    || if high {
                        score > scores[i]
                    } else {
                        score < scores[i]
                    };
                if better {
                    scores[i] = score;
                    for b in 0..bands {
                        let at = b * pixels + i;
                        kept[at] = scene[at];
                    }
                }
            }
        }
    }

    /// Add a bbox scene, claiming whole pixels for First. Returns true if later scenes
    /// can no longer contribute. The input is band-major with one sample per band and pixel.
    pub fn add_pixels(&mut self, scene: &[T], integer: bool) -> bool {
        if scene.len() != self.bands * self.pixels {
            return false;
        }
        let (Selection::First, State::Kept(kept)) = (self.method, &mut self.state) else {
            self.add(scene.iter().copied(), integer);
            return false;
        };
        self.scenes += 1;
        let mut complete = true;
        for i in 0..self.pixels {
            let indices = (i..kept.len()).step_by(self.pixels);
            if indices.clone().any(|at| !kept[at].is_nan()) {
                continue;
            }
            if indices.clone().any(|at| !scene[at].is_nan()) {
                for at in indices {
                    kept[at] = scene[at];
                }
            } else {
                complete = false;
            }
        }
        complete
    }

    /// Whether nothing a later scene holds could change the result: with `first`, once
    /// every value is there. rio-tiler stops reading then.
    pub fn is_done(&self) -> bool {
        match (&self.state, self.method) {
            (State::Kept(kept), Selection::First) => {
                self.scenes > 0 && kept.iter().all(|v| !v.is_nan())
            }
            _ => false,
        }
    }

    /// Borrow held scene planes for GPU compositing when the fold retains all scenes in memory
    /// (`State::All`), `scenes >= 3`, and integer truncation does not apply. Streaming methods
    /// (`First`, `Highest`, `Lowest`, `Mean`, `Stdev`, `Count`) fold in O(1) per-pixel state on
    /// CPU without allocating a scene stack, so they return `None`.
    pub fn held_scenes_for_gpu(&self) -> Option<(usize, &[Vec<T>])> {
        if self.method.gpu_capable()
            && (!self.integer || !self.method.truncates_integers())
            && self.scenes >= 3
            && let State::All(ref scenes) = self.state
        {
            return Some((self.bands, scenes.as_slice()));
        }
        None
    }

    /// The values the method leaves. `None` when no scene was taken.
    pub fn finish(self) -> Option<Selected<T>> {
        if self.scenes == 0 {
            return None;
        }
        let len = self.bands * self.pixels;
        let integer = self.integer;
        // As `astype` does for an integer type: toward zero.
        let cast = |v: f64| T::from_f64(if integer { v.trunc() } else { v });
        let values = match self.state {
            State::Kept(kept) => kept,
            State::LastBand { kept, .. } => {
                return Some(Selected {
                    bands: self.bands - 1,
                    values: kept,
                });
            }
            #[cfg(feature = "expr-vm")]
            State::Scored { kept, .. } => kept,
            State::Moments {
                sum,
                squares,
                count,
                ..
            } => {
                let mut values = vec![T::NAN; len];
                for i in 0..len {
                    if count[i] == 0 {
                        continue;
                    }
                    let n = f64::from(count[i]);
                    let mean = sum[i] / n;
                    values[i] = if self.method == Selection::Mean {
                        cast(mean)
                    } else if !mean.is_finite() || squares[i].is_nan() {
                        // Guard against `f64::NAN.max(0.0) == 0.0` and non-finite inputs (±Inf).
                        T::NAN
                    } else {
                        // The population figure, as `numpy.ma.std` gives; never cast.
                        T::from_f64((squares[i] / n).max(0.0).sqrt())
                    };
                }
                values
            }
            State::All(all) => {
                if self.method == Selection::Medoid {
                    return Some(Selected {
                        bands: self.bands,
                        values: medoid_cpu(&all, self.bands, self.pixels),
                    });
                }
                let mut values = vec![T::NAN; len];
                let mut column: Vec<T> = Vec::with_capacity(self.scenes);
                use cogzilla_raster::{PopulationPolicy, filter_quantile_population};
                for (i, out) in values.iter_mut().enumerate() {
                    column.clear();
                    column.extend(filter_quantile_population(
                        all.iter().map(|scene| scene[i]),
                        PopulationPolicy::FiniteOnly,
                        T::to_f64,
                    ));
                    let n = column.len();
                    if n == 0 {
                        continue;
                    }
                    match self.method {
                        Selection::Median => *out = percentile_linear(&mut column, 50, integer),
                        Selection::Percentile(p) => {
                            *out = percentile_linear(&mut column, p, integer)
                        }
                        Selection::Iqr => {
                            // IQR is a dispersion metric: keep floating-point precision even on
                            // whole-number rasters, and return 0.0 when only one valid scene exists.
                            *out = if n == 1 {
                                T::ZERO
                            } else {
                                T::from_f64(iqr_linear(&mut column))
                            };
                        }
                        _ => unreachable!(),
                    }
                }
                values
            }
            // One band, and no pixel of it is masked.
            State::Count(counts) => {
                return Some(Selected {
                    bands: 1,
                    values: counts,
                });
            }
        };
        Some(Selected {
            bands: self.bands,
            values,
        })
    }
}

/// Overflow-safe linear interpolation between two finite `f64` endpoints for `frac in [0, 1]`.
#[inline]
fn lerp_finite(a: f64, b: f64, frac: f64) -> f64 {
    if frac == 0.0 {
        a
    } else if frac == 1.0 {
        b
    } else if frac == 0.5 {
        a.midpoint(b)
    } else if (a < 0.0) != (b < 0.0) {
        (1.0 - frac) * a + frac * b
    } else {
        a + frac * (b - a)
    }
}

// The numerator fits in i128 even for 100 * u64::MAX. Divide the entire sum
// so negative results truncate toward zero, including when the interval crosses zero.
fn weighted_integer(a: i128, b: i128, weight: u8) -> i128 {
    let w = i128::from(weight);
    ((100 - w) * a + w * b) / 100
}

/// Type-7 rank in exact hundredths, including when the rank is itself integral.
fn percentile_linear<T: Sample>(vals: &mut [T], p: u8, integer: bool) -> T {
    if !integer {
        return T::from_f64(quantile_linear(vals, f64::from(p) / 100.0));
    }
    let rank = (vals.len() - 1) as u128 * u128::from(p.min(100));
    let weight = (rank % 100) as u8;
    let (_, lo, right) = vals.select_nth_unstable_by((rank / 100) as usize, T::total_order);
    if weight == 0 {
        return lo.integer_lerp(*lo, 0);
    }
    let hi = right.iter().copied().min_by(T::total_order).unwrap_or(*lo);
    lo.integer_lerp(hi, weight)
}

/// NumPy Type-7 (`method="linear"`) quantile in `O(n)` via partial selection.
fn quantile_linear<T: Sample>(vals: &mut [T], q: f64) -> f64 {
    let n = vals.len();
    debug_assert!(n > 0);
    if n == 1 {
        return vals[0].to_f64();
    }
    let pos = q * (n - 1) as f64;
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let (_, v_lo, right) = vals.select_nth_unstable_by(lo, T::total_order);
    let a = v_lo.to_f64();
    if hi == lo {
        a
    } else {
        let b = right
            .iter()
            .copied()
            .min_by(T::total_order)
            .map_or(a, T::to_f64);
        lerp_finite(a, b, pos - lo as f64)
    }
}

/// Exact `p75 - p25` (Type-7 linear interpolation), guaranteed `>= 0.0`.
fn iqr_linear<T: Sample>(vals: &mut [T]) -> f64 {
    let n = vals.len();
    if n <= 1 {
        return 0.0;
    }
    if n <= 64 {
        vals.sort_unstable_by(T::total_order);
        let at = |q: f64| -> f64 {
            let pos = q * (n - 1) as f64;
            let lo = (pos.floor() as usize).min(n - 1);
            let hi = (pos.ceil() as usize).min(n - 1);
            let a = vals[lo].to_f64();
            if hi == lo {
                a
            } else {
                lerp_finite(a, vals[hi].to_f64(), pos - lo as f64)
            }
        };
        return (at(0.75) - at(0.25)).max(0.0);
    }
    // For n > 64, ceil(0.25 * (n - 1)) < floor(0.75 * (n - 1)), so Q1 indices sit strictly
    // inside the left partition produced by Q3 selection.
    let pos75 = 0.75 * (n - 1) as f64;
    let lo75 = (pos75.floor() as usize).min(n - 1);
    let hi75 = (pos75.ceil() as usize).min(n - 1);
    let (left, v_lo75, right) = vals.select_nth_unstable_by(lo75, T::total_order);
    let a75 = v_lo75.to_f64();
    let q75 = if hi75 == lo75 {
        a75
    } else {
        let b75 = right
            .iter()
            .copied()
            .min_by(T::total_order)
            .map_or(a75, T::to_f64);
        lerp_finite(a75, b75, pos75 - lo75 as f64)
    };
    let pos25 = 0.25 * (n - 1) as f64;
    let lo25 = pos25.floor() as usize;
    let hi25 = pos25.ceil() as usize;
    let (_, v_lo25, right25) = left.select_nth_unstable_by(lo25, T::total_order);
    let a25 = v_lo25.to_f64();
    let q25 = if hi25 == lo25 {
        a25
    } else {
        let b25 = right25
            .iter()
            .copied()
            .min_by(T::total_order)
            .map_or(a25, T::to_f64);
        lerp_finite(a25, b25, pos25 - lo25 as f64)
    };
    (q75 - q25).max(0.0)
}

/// Multi-band medoid: pick the single scene index whose finite all-band vector minimizes
/// squared L2 distance to the per-band marginal median (earliest scene wins exact ties).
fn medoid_cpu<T: Sample>(all: &[Vec<T>], bands: usize, pixels: usize) -> Vec<T> {
    let mut values = vec![T::NAN; bands * pixels];
    let n_scenes = all.len();
    let mut valid_scenes: Vec<usize> = Vec::with_capacity(n_scenes);
    let mut col: Vec<T> = Vec::with_capacity(n_scenes);
    let mut dists: Vec<f64> = Vec::with_capacity(n_scenes);
    for px in 0..pixels {
        valid_scenes.clear();
        for (s, scene) in all.iter().enumerate() {
            if (0..bands).all(|b| scene[b * pixels + px].is_finite()) {
                valid_scenes.push(s);
            }
        }
        let k = valid_scenes.len();
        if k == 0 {
            continue;
        }
        let best_s = if k == 1 {
            valid_scenes[0]
        } else {
            dists.clear();
            dists.resize(k, 0.0);
            for b in 0..bands {
                let off = b * pixels + px;
                col.clear();
                col.extend(valid_scenes.iter().map(|&s| all[s][off]));
                let (_, &mut lo, right) = col.select_nth_unstable_by((k - 1) / 2, T::total_order);
                let hi = if k.is_multiple_of(2) {
                    right.iter().copied().min_by(T::total_order).unwrap_or(lo)
                } else {
                    lo
                };
                for (j, &s) in valid_scenes.iter().enumerate() {
                    let d = all[s][off].distance_from_midpoint(lo, hi);
                    dists[j] += d * d;
                }
            }
            let mut best_s = valid_scenes[0];
            let mut best_d = dists[0];
            for (j, &s) in valid_scenes.iter().enumerate().skip(1) {
                if dists[j] < best_d {
                    best_d = dists[j];
                    best_s = s;
                }
            }
            best_s
        };
        for b in 0..bands {
            values[b * pixels + px] = all[best_s][b * pixels + px];
        }
    }
    values
}

#[cfg(test)]
mod tests;
