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
        let normalized = if lower == "std" { "stdev" } else { lower.as_str() };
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
        matches!(self, Self::Median | Self::Percentile(_) | Self::Iqr | Self::Medoid)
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

    /// Matching GPU shader mode, or `None` for CPU-only methods (`LastBand*`, `Quality*`).
    pub const fn gpu(self) -> Option<cogzilla_raster::GpuPixelSelection> {
        use cogzilla_raster::GpuPixelSelection as G;
        match self {
            Self::First => Some(G::First),
            Self::Highest => Some(G::Highest),
            Self::Lowest => Some(G::Lowest),
            Self::Mean => Some(G::Mean),
            Self::Median => Some(G::Median),
            Self::Stdev => Some(G::Stdev),
            Self::Count => Some(G::Count),
            Self::Percentile(p) => Some(G::Percentile(p)),
            Self::Iqr => Some(G::Iqr),
            Self::Medoid => Some(G::Medoid),
            Self::LastBandLow | Self::LastBandHigh | Self::QualityHigh | Self::QualityLow => None,
        }
    }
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
    ($t:ty) => {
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
            fn distance_from_midpoint(self, lo: Self, hi: Self) -> f64 {
                // Center exact integers before converting the distance for the medoid score.
                let (Some(v), Some(lo), Some(hi)) = (self, lo, hi) else { return f64::NAN };
                (2 * i128::from(v) - i128::from(lo) - i128::from(hi)) as f64 * 0.5
            }
        }
    };
}
integer_sample!(i64);
integer_sample!(u64);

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
    /// `first`, `highest`, `lowest` and the last-band methods: the value kept so far.
    Kept(Vec<T>),
    /// `quality_high` and `quality_low`: full scene tuple for the highest/lowest
    /// quality score seen so far at each pixel (`scores` initialized to `f64::NAN`),
    /// together with the validated scalar quality-score program and the number of
    /// input bands `program` indexes (normally `bands`, or raw scene bands when an
    /// expression transforms the output planes before folding).
    Scored { kept: Vec<T>, scores: Vec<f64>, program: crate::point_expr::Program, score_bands: usize },
    /// `mean` and `stdev`: the sum, the sum of squared distances from the mean and how many
    /// values went into them.
    Moments { anchor: Vec<f64>, sum: Vec<f64>, squares: Vec<f64>, count: Vec<u32> },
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
            scene.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])),
            integer,
        );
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
                let Some(expr_str) = quality_expr else {
                    return Err(PixelSelectionError(format!(
                        "pixel_selection={} requires ?quality_expr=...",
                        method.name()
                    )));
                };
                let program = crate::point_expr::Program::parse(expr_str, score_bands)
                    .map_err(PixelSelectionError)?;
                if program.len() != 1 {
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
            _ => {
                if quality_expr.is_some() {
                    return Err(PixelSelectionError(format!(
                        "quality_expr requires pixel_selection=quality_high or quality_low (got {})",
                        method.name()
                    )));
                }
                match method {
                    Selection::First
                    | Selection::Highest
                    | Selection::Lowest
                    | Selection::LastBandLow
                    | Selection::LastBandHigh => State::Kept(vec![T::NAN; len]),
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

    /// Take one scene: `bands * pixels` values, band after band, NaN where it has no data.
    ///
    /// `integer` says whether this scene's samples are whole numbers; once any non-integer scene
    /// is added, the fold preserves fractional results for the remainder of the reduction.
    pub fn add(&mut self, scene: impl Iterator<Item = T>, integer: bool) {
        self.scenes += 1;
        self.integer &= integer;
        match &mut self.state {
            State::Kept(kept) if self.method.by_last_band() => {
                // rio-tiler compares the last bands as stored, masked or not; a value that
                // is not there is taken as the number that stands for it in the raster.
                let absent = self.absent;
                let stored = |v: T| if v.is_nan() { absent } else { v };
                let high = self.method == Selection::LastBandHigh;
                let (pixels, last) = (self.pixels, (self.bands - 1) * self.pixels);
                let scene: Vec<T> = scene.take(kept.len()).collect();
                if scene.len() != kept.len() {
                    return;
                }
                // Each pixel is decided once, by the last bands as they were, for all its bands.
                let bands = self.bands;
                for i in 0..pixels {
                    let (new, old) = (stored(scene[last + i]), stored(kept[last + i]));
                    let beyond = if high { new > old } else { new < old };
                    for band in 0..bands {
                        let at = band * pixels + i;
                        if (beyond && !scene[at].is_nan()) || kept[at].is_nan() {
                            kept[at] = scene[at];
                        }
                    }
                }
            }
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
            State::Scored { kept, scores, program, score_bands } => {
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
            State::Moments { anchor, sum, squares, count } => {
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
        match &mut self.state {
            State::Scored { kept, scores, program, score_bands } => {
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
        match &mut self.state {
            State::Scored { kept, scores, program, score_bands } => {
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
        program: &crate::point_expr::Program,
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
        program: &crate::point_expr::Program,
    ) {
        let mut px_bands = vec![f64::NAN; score_bands];
        for i in 0..pixels {
            if (0..bands).all(|b| scene[b * pixels + i].is_nan()) {
                continue;
            }
            for (b, slot) in px_bands.iter_mut().enumerate() {
                let v = score_at(b, i);
                *slot = if v.is_nan() { f64::NAN } else { v.to_f64() };
            }
            let score = program.eval(0, &px_bands);
            if score.is_finite() {
                let better = scores[i].is_nan()
                    || if high { score > scores[i] } else { score < scores[i] };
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
            (State::Kept(kept), Selection::First) => self.scenes > 0 && kept.iter().all(|v| !v.is_nan()),
            _ => false,
        }
    }

    /// Borrow held scene planes for GPU compositing when the fold retains all scenes in memory
    /// (`State::All`), `scenes >= 3`, and integer truncation does not apply. Streaming methods
    /// (`First`, `Highest`, `Lowest`, `Mean`, `Stdev`, `Count`) fold in O(1) per-pixel state on
    /// CPU without allocating a scene stack, so they return `None`.
    pub fn held_scenes_for_gpu(&self) -> Option<(usize, &[Vec<T>])> {
        if self.method.gpu().is_some()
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
            State::Kept(mut kept) => {
                if self.method.by_last_band() {
                    kept.truncate(len - self.pixels);
                    return Some(Selected { bands: self.bands - 1, values: kept });
                }
                kept
            }
            State::Scored { kept, .. } => kept,
            State::Moments { sum, squares, count, .. } => {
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
                let finite_only = !matches!(self.method, Selection::Median);
                for (i, out) in values.iter_mut().enumerate() {
                    column.clear();
                    column.extend(all.iter().map(|scene| scene[i]).filter(|v| {
                        if finite_only {
                            v.is_finite()
                        } else {
                            !v.is_nan()
                        }
                    }));
                    let n = column.len();
                    if n == 0 {
                        continue;
                    }
                    match self.method {
                        Selection::Median => {
                            *out = cast(quantile_linear(&mut column, 0.5));
                        }
                        Selection::Percentile(p) => {
                            *out = cast(quantile_linear(&mut column, f64::from(p) / 100.0));
                        }
                        Selection::Iqr => {
                            // IQR is a dispersion metric: keep floating-point precision even on
                            // whole-number rasters, and return 0.0 when only one valid scene exists.
                            *out = if n == 1 { T::ZERO } else { T::from_f64(iqr_linear(&mut column)) };
                        }
                        _ => unreachable!(),
                    }
                }
                values
            }
            // One band, and no pixel of it is masked.
            State::Count(counts) => return Some(Selected { bands: 1, values: counts }),
        };
        Some(Selected { bands: self.bands, values })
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
mod tests {
    use super::*;

    const N: f32 = f32::NAN;

    /// `method` over `scenes`, taken in order.
    fn select(method: Selection, scenes: &[Vec<u8>], bands: usize, pixels: usize, integer: bool) -> Option<Selected> {
        let mut fold = Fold::try_new(method, bands, pixels, None).expect("valid fold");
        scenes.iter().for_each(|s| fold.add_le_bytes(s, integer));
        fold.finish()
    }

    fn scene(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Compare allowing for NaN, which is equal to nothing.
    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x.is_nan() && y.is_nan()) || x == y)
    }

    /// One band, four pixels, three scenes. The expected values are numpy's for
    /// `numpy.ma.masked_invalid([[3, nan, 7, nan], [5, 2, nan, nan], [4, 9, 8, nan]])`.
    fn three() -> Vec<Vec<u8>> {
        vec![scene(&[3.0, N, 7.0, N]), scene(&[5.0, 2.0, N, N]), scene(&[4.0, 9.0, 8.0, N])]
    }

    #[test]
    fn names_are_titilers() {
        for (name, method) in [
            ("highest", Selection::Highest),
            ("lowest", Selection::Lowest),
            ("mean", Selection::Mean),
            ("median", Selection::Median),
            ("p50", Selection::Median),
            ("percentile_50", Selection::Median),
            ("p10", Selection::Percentile(10)),
            ("p20", Selection::Percentile(20)),
            ("p25", Selection::Percentile(25)),
            ("p75", Selection::Percentile(75)),
            ("p90", Selection::Percentile(90)),
            ("percentile_25", Selection::Percentile(25)),
            ("iqr", Selection::Iqr),
            ("medoid", Selection::Medoid),
            ("quality_high", Selection::QualityHigh),
            ("qualityhigh", Selection::QualityHigh),
            ("quality_low", Selection::QualityLow),
            ("qualitylow", Selection::QualityLow),
            ("stdev", Selection::Stdev),
            ("count", Selection::Count),
        ] {
            assert_eq!(Selection::parse(name), Some(method));
        }
        assert_eq!(Selection::parse("first"), Some(Selection::First));
        assert_eq!(Selection::parse("lastbandlow"), Some(Selection::LastBandLow));
        assert_eq!(Selection::parse("lastbandhigh"), Some(Selection::LastBandHigh));
        for name in ["sum", "Highest", "", "p0", "p100", "percentile_0", "percentile_100"] {
            assert_eq!(Selection::parse(name), None, "{name}");
        }
    }

    #[test]
    fn highest_and_lowest_ignore_missing_values() {
        let got = select(Selection::Highest, &three(), 1, 4, true).unwrap();
        assert!(same(&got.values, &[5.0, 9.0, 8.0, N]), "{got:?}");
        let got = select(Selection::Lowest, &three(), 1, 4, true).unwrap();
        assert!(same(&got.values, &[3.0, 2.0, 7.0, N]), "{got:?}");
    }

    #[test]
    fn mean_and_median_are_cast_back_for_whole_numbers() {
        // Means 4, 5.5, 7.5; medians 4, 5.5, 7.5.
        let got = select(Selection::Mean, &three(), 1, 4, true).unwrap();
        assert!(same(&got.values, &[4.0, 5.0, 7.0, N]), "{got:?}");
        let got = select(Selection::Mean, &three(), 1, 4, false).unwrap();
        assert!(same(&got.values, &[4.0, 5.5, 7.5, N]), "{got:?}");
        let got = select(Selection::Median, &three(), 1, 4, true).unwrap();
        assert!(same(&got.values, &[4.0, 5.0, 7.0, N]), "{got:?}");
        let got = select(Selection::Median, &three(), 1, 4, false).unwrap();
        assert!(same(&got.values, &[4.0, 5.5, 7.5, N]), "{got:?}");
        // Toward zero, not down: the mean of -3 and -4 is -3.5 and casts to -3.
        let got = select(Selection::Mean, &[scene(&[-3.0]), scene(&[-4.0])], 1, 1, true).unwrap();
        assert_eq!(got.values, [-3.0]);
    }

    #[test]
    fn stdev_is_the_population_figure_and_is_never_cast() {
        let got = select(Selection::Stdev, &three(), 1, 4, true).unwrap();
        // std([3, 5, 4]) = 0.8165, std([2, 9]) = 3.5, std([7, 8]) = 0.5.
        assert!((got.values[0] - 0.816_496_6).abs() < 1e-6, "{got:?}");
        assert_eq!(&got.values[1..3], [3.5, 0.5]);
        assert!(got.values[3].is_nan());
        // One value has no spread.
        let got = select(Selection::Stdev, &[scene(&[41.0])], 1, 1, true).unwrap();
        assert_eq!(got.values, [0.0]);
        // A small spread around a large value is kept.
        let mut fold = Fold::<f64>::try_new(Selection::Stdev, 1, 1, None).expect("valid fold");
        let base = 2.0_f64.powi(52);
        fold.add([base + 1.0].into_iter(), false);
        fold.add([base + 2.0].into_iter(), false);
        assert_eq!(fold.finish().unwrap().values, [0.5]);
    }

    #[test]
    fn count_is_one_band_valid_everywhere() {
        let got = select(Selection::Count, &three(), 1, 4, true).unwrap();
        assert_eq!(got, Selected { bands: 1, values: vec![3.0, 2.0, 2.0, 0.0] });
        // Of several bands, the first's counts.
        let two_bands = [scene(&[1.0, N, N, N]), scene(&[1.0, 1.0, N, 1.0])];
        let got = select(Selection::Count, &two_bands, 2, 2, true).unwrap();
        assert_eq!(got, Selected { bands: 1, values: vec![2.0, 1.0] });
    }

    #[test]
    fn each_band_is_decided_on_its_own() {
        // Two bands of two pixels: band one is higher in the first scene, band two in the second.
        let scenes = [scene(&[9.0, 9.0, 1.0, 1.0]), scene(&[2.0, N, 8.0, 8.0])];
        let got = select(Selection::Highest, &scenes, 2, 2, true).unwrap();
        assert_eq!(got, Selected { bands: 2, values: vec![9.0, 9.0, 8.0, 8.0] });
    }

    #[test]
    fn no_scenes_is_no_picture() {
        assert_eq!(select(Selection::Mean, &[], 1, 4, true), None);
        assert_eq!(select(Selection::Count, &[], 1, 4, true), None);
    }

    #[test]
    fn first_keeps_the_first_value_and_knows_when_it_is_done() {
        let mut fold = Fold::<f32>::try_new(Selection::First, 1, 4, None).expect("valid fold");
        assert!(!fold.is_done());
        fold.add_le_bytes(&scene(&[3.0, N, 7.0, N]), true);
        assert!(!fold.is_done());
        fold.add_le_bytes(&scene(&[5.0, 2.0, N, N]), true);
        assert!(!fold.is_done());
        fold.add_le_bytes(&scene(&[4.0, 9.0, 8.0, 1.0]), true);
        assert!(fold.is_done());
        assert_eq!(fold.finish().unwrap(), Selected { bands: 1, values: vec![3.0, 2.0, 7.0, 1.0] });
        // The other methods are never done before the scenes are.
        let mut fold = Fold::<f32>::try_new(Selection::Highest, 1, 1, None).expect("valid fold");
        fold.add_le_bytes(&scene(&[3.0]), true);
        assert!(!fold.is_done());
    }

    #[test]
    fn the_last_band_decides_and_is_left_out() {
        // Two bands of three pixels: values, then the band that decides.
        let scenes = [
            scene(&[10.0, 20.0, N, /* decides */ 5.0, 5.0, N]),
            scene(&[11.0, 21.0, 31.0, /* decides */ 9.0, 1.0, 4.0]),
            scene(&[N, 22.0, 32.0, /* decides */ 99.0, 3.0, 2.0]),
        ];
        let got = select(Selection::LastBandHigh, &scenes, 2, 3, true).unwrap();
        // Pixel one: 9 beats 5; 99 would beat 9, but that scene has no value there.
        assert_eq!(got, Selected { bands: 1, values: vec![11.0, 20.0, 31.0] });
        let got = select(Selection::LastBandLow, &scenes, 2, 3, true).unwrap();
        // Pixel three: nothing kept, so the first value there; then 2 is below 4.
        assert_eq!(got, Selected { bands: 1, values: vec![10.0, 21.0, 32.0] });
    }

    #[test]
    fn statistics_are_worked_out_in_double_precision() {
        let scenes = [vec![0.1f64, f64::NAN, 3.0], vec![0.2, 5.0, 4.0], vec![0.4, 7.0, f64::NAN]];
        let run = |method, integer| {
            let mut fold = Fold::<f64>::try_new(method, 1, 3, None).expect("valid fold");
            scenes.iter().for_each(|s| fold.add(s.iter().copied(), integer));
            fold.finish().unwrap().values
        };
        assert_eq!(run(Selection::Mean, false), [(0.1 + 0.2 + 0.4) / 3.0, 6.0, 3.5]);
        assert_eq!(run(Selection::Median, false), [0.2, 6.0, 3.5]);
        assert_eq!(run(Selection::Median, true), [0.0, 6.0, 3.0]);
        assert_eq!(run(Selection::Highest, false), [0.4, 7.0, 4.0]);
        assert_eq!(run(Selection::Count, false), [3.0, 2.0, 2.0]);
    }

    #[test]
    fn what_a_method_works_in_is_known_beforehand() {
        let px = 1000;
        assert_eq!(Fold::<f32>::working_bytes(Selection::First, 3, px), 3 * px * 4);
        assert_eq!(Fold::<f64>::working_bytes(Selection::Highest, 3, px), 3 * px * 8);
        assert_eq!(Fold::<f32>::working_bytes(Selection::Mean, 3, px), 3 * px * 12);
        assert_eq!(Fold::<f32>::working_bytes(Selection::Stdev, 3, px), 3 * px * 28);
        assert_eq!(Fold::<f32>::working_bytes(Selection::Count, 3, px), px * 4);
        assert_eq!(Fold::<f32>::working_bytes(Selection::Median, 3, px), 0);
    }

    #[test]
    fn stdev_returns_nan_for_non_finite_inputs_regardless_of_scene_order() {
        for scenes in [
            vec![vec![2.0f32], vec![f32::INFINITY]],
            vec![vec![f32::INFINITY], vec![2.0f32]],
            vec![vec![f32::INFINITY]],
            vec![vec![f32::NEG_INFINITY], vec![2.0f32]],
        ] {
            let mut fold = Fold::<f32>::try_new(Selection::Stdev, 1, 1, None).expect("valid fold");
            for s in &scenes {
                fold.add(s.iter().copied(), false);
            }
            let out = fold.finish().unwrap();
            assert!(
                out.values[0].is_nan(),
                "expected NaN stdev for {scenes:?}, got {:?}",
                out.values[0]
            );
        }
    }

    #[test]
    fn only_median_percentile_and_iqr_hold_scenes() {
        for method in [Selection::Median, Selection::Percentile(25), Selection::Iqr, Selection::Medoid] {
            assert_eq!(Fold::<f32>::held_bytes(method, 10, 3, 256 * 256), 10 * 3 * 65536 * 4);
            assert_eq!(Fold::<f64>::held_bytes(method, 10, 3, 256 * 256), 10 * 3 * 65536 * 8);
            assert_eq!(Fold::<f32>::working_bytes(method, 3, 1000), 0);
        }
        for method in [
            Selection::Highest,
            Selection::Lowest,
            Selection::Mean,
            Selection::Stdev,
            Selection::Count,
            Selection::QualityHigh,
            Selection::QualityLow,
        ] {
            assert_eq!(Fold::<f32>::held_bytes(method, 10_000, 3, 512 * 512), 0);
        }
        assert_eq!(
            Fold::<f32>::working_bytes(Selection::QualityHigh, 3, 1000),
            3 * 1000 * 4 + 1000 * 8
        );
        let err = Fold::<f32>::check_held_limit(
            Selection::Percentile(25),
            100,
            3,
            256 * 256,
            64 * 1024 * 1024,
            "tile_size",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("pixel_selection=p25 exceeds memory budget (64 MiB limit)"), "{err}");
    }

    #[test]
    fn selection_gpu_mapping_covers_all_wire_codes_and_excludes_lastband() {
        use cogzilla_raster::GpuPixelSelection;

        let all_api = [
            Selection::First,
            Selection::Highest,
            Selection::Lowest,
            Selection::Mean,
            Selection::Median,
            Selection::Stdev,
            Selection::Count,
            Selection::Percentile(25),
            Selection::Iqr,
            Selection::Medoid,
            Selection::LastBandLow,
            Selection::LastBandHigh,
            Selection::QualityHigh,
            Selection::QualityLow,
        ];
        let gpu_mapped: Vec<GpuPixelSelection> = all_api.iter().filter_map(|m| m.gpu()).collect();
        assert_eq!(
            gpu_mapped.as_slice(),
            &GpuPixelSelection::ALL,
            "Selection::gpu() must map 1-to-1 onto GpuPixelSelection::ALL in wire-code order"
        );
        assert!(Selection::LastBandLow.gpu().is_none());
        assert!(Selection::LastBandHigh.gpu().is_none());
        assert!(Selection::QualityHigh.gpu().is_none());
        assert!(Selection::QualityLow.gpu().is_none());
        assert_eq!(Selection::Percentile(20).gpu(), Some(GpuPixelSelection::Percentile(20)));
        assert_eq!(Selection::Iqr.gpu(), Some(GpuPixelSelection::Iqr));
        assert_eq!(Selection::Medoid.gpu(), Some(GpuPixelSelection::Medoid));
    }

    #[test]
    fn percentiles_and_iqr_resist_clouds_and_preserve_numpy_type7() {
        // 10 scenes at pixel 0: 2 cloud shadows (120, 140), 4 clear vegetation (1400, 1450, 1500, 1550),
        // 4 dense clouds (9200, 9400, 9600, 9800). Plus pixel 1 all-NaN, pixel 2 singleton [42.0].
        let stack = [120.0f32, 9600.0, 1450.0, 9400.0, 140.0, 1550.0, 9800.0, 1500.0, 9200.0, 1400.0];
        let scenes: Vec<Vec<u8>> = stack
            .iter()
            .enumerate()
            .map(|(i, &v)| scene(&[v, N, if i == 3 { 42.0 } else { N }]))
            .collect();

        // Sorted finite values at px 0: [120, 140, 1400, 1450, 1500, 1550, 9200, 9400, 9600, 9800] (n = 10)
        // idx(0.25) = 2.25 -> 1400 + 0.25*(1450 - 1400) = 1412.5
        // idx(0.50) = 4.5  -> (1500 + 1550)/2 = 1525.0
        // idx(0.75) = 6.75 -> 9200 + 0.75*(9400 - 9200) = 9350.0
        // mean = 4361.0 (heavily cloud-contaminated!), p25 rejects the 4 clouds cleanly.
        let p25 = select(Selection::Percentile(25), &scenes, 1, 3, false).unwrap();
        assert!((p25.values[0] - 1412.5).abs() < 1e-4, "{p25:?}");
        assert!(p25.values[1].is_nan());
        assert_eq!(p25.values[2], 42.0);

        let p25_int = select(Selection::Percentile(25), &scenes, 1, 3, true).unwrap();
        assert_eq!(p25_int.values[0], 1412.0);

        let p50 = select(Selection::Percentile(50), &scenes, 1, 3, false).unwrap();
        let med = select(Selection::Median, &scenes, 1, 3, false).unwrap();
        assert!(same(&p50.values, &med.values));
        assert!((med.values[0] - 1525.0).abs() < 1e-4);

        let iqr = select(Selection::Iqr, &scenes, 1, 3, true).unwrap();
        // IQR is never truncated on integer inputs and equals 0.0 when k=1 valid observation.
        assert!((iqr.values[0] - (9350.0 - 1412.5)).abs() < 1e-3, "{iqr:?}");
        assert!(iqr.values[1].is_nan());
        assert_eq!(iqr.values[2], 0.0);
    }

    #[test]
    fn iqr_on_integers_stays_float_and_ignores_non_finite() {
        let scenes = [
            scene(&[1.0]),
            scene(&[2.0]),
            scene(&[f32::INFINITY]),
            scene(&[3.0]),
            scene(&[f32::NEG_INFINITY]),
            scene(&[4.0]),
        ];
        // Finite sorted [1, 2, 3, 4]: Q3=3.25, Q1=1.75 => IQR=1.5 (not integer truncated to 1.0).
        let got = select(Selection::Iqr, &scenes, 1, 1, true).unwrap();
        assert!((got.values[0] - 1.5).abs() < 1e-6, "{got:?}");

        // GPU eligibility: integers block Median/Percentile (truncation), allow Iqr (always float).
        let mut fold_med = Fold::<f32>::try_new(Selection::Median, 1, 1, None).expect("valid fold");
        let mut fold_iqr = Fold::<f32>::try_new(Selection::Iqr, 1, 1, None).expect("valid fold");
        for s in [&scene(&[1.0]), &scene(&[2.0]), &scene(&[3.0])] {
            fold_med.add_le_bytes(s, true);
            fold_iqr.add_le_bytes(s, true);
        }
        assert!(fold_med.held_scenes_for_gpu().is_none());
        assert!(fold_iqr.held_scenes_for_gpu().is_some());
    }

    #[test]
    fn big_stack_percentiles_and_iqr_match_full_sort() {
        // Exercises both <= 64 and > 64 O(n) select_nth paths across varying lengths and ties.
        for n in [2usize, 3, 4, 17, 64, 65, 83, 120] {
            let mut fold_p10 = Fold::<f64>::try_new(Selection::Percentile(10), 1, 1, None).expect("valid fold");
            let mut fold_p90 = Fold::<f64>::try_new(Selection::Percentile(90), 1, 1, None).expect("valid fold");
            let mut fold_iqr = Fold::<f64>::try_new(Selection::Iqr, 1, 1, None).expect("valid fold");
            let mut raw = Vec::with_capacity(n);
            for i in 0..n {
                // Deterministic non-monotone sequence with duplicates.
                let v = (((i * 37 + 13) % 29) as f64) * 1.25 - 7.0;
                raw.push(v);
                fold_p10.add([v].into_iter(), false);
                fold_p90.add([v].into_iter(), false);
                fold_iqr.add([v].into_iter(), false);
            }
            raw.sort_by(f64::total_cmp);
            let ref_q = |q: f64| -> f64 {
                let pos = q * (n - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                raw[lo] + (raw[hi] - raw[lo]) * (pos - lo as f64)
            };
            let got_p10 = fold_p10.finish().unwrap().values[0];
            let got_p90 = fold_p90.finish().unwrap().values[0];
            let got_iqr = fold_iqr.finish().unwrap().values[0];
            assert!((got_p10 - ref_q(0.10)).abs() < 1e-12, "n={n}: {got_p10} vs {}", ref_q(0.10));
            assert!((got_p90 - ref_q(0.90)).abs() < 1e-12, "n={n}: {got_p90} vs {}", ref_q(0.90));
            assert!(
                (got_iqr - (ref_q(0.75) - ref_q(0.25))).abs() < 1e-12,
                "n={n}: {got_iqr} vs {}",
                ref_q(0.75) - ref_q(0.25)
            );
        }
    }

    #[test]
    fn medoid_preserves_scene_tuples_excludes_partial_nodata_and_breaks_ties_earliest() {
        // 3 bands, 3 pixels, 6 scenes:
        // Pixel 0 valid scenes (5 complete tuples; s5 has partial nodata on B3 -> excluded):
        //   s0: (50, 900, 10)   [green outlier]
        //   s1: (10, 150, 900)  [blue outlier]
        //   s2: (52, 152, 15)   [authentic clear tuple -> medoid winner!]
        //   s3: (900, 910, 920) [bright cloud]
        //   s4: (15, 20, 12)    [dark shadow]
        //   s5: (50, 152, NaN)  [partial-band nodata -> excluded!]
        // Marginal median across s0..s4 is chimera (50, 152, 15) -> nearest real tuple is s2 (52, 152, 15).
        // Pixel 1: distance tie between s0 (10,20,30) and s1 (20,10,40) -> earliest s0 wins.
        // Pixel 2: only partial-band scenes -> NaN across all 3 bands.
        let scenes = [
            scene(&[50.0,  10.0, 1.0,   900.0, 20.0, 2.0,   10.0, 30.0, N]),
            scene(&[10.0,  20.0, N,     150.0, 10.0, 5.0,  900.0, 40.0, 6.0]),
            scene(&[52.0,  N,    7.0,   152.0, N,    8.0,   15.0, N,    N]),
            scene(&[900.0, N,    N,     910.0, N,    N,    920.0, N,    N]),
            scene(&[15.0,  N,    N,      20.0, N,    N,     12.0, N,    N]),
            scene(&[50.0,  N,    N,     152.0, N,    N,      N,   N,    N]),
        ];
        // Note `integer = true` must NOT truncate or disturb medoid selection.
        let got = select(Selection::Medoid, &scenes, 3, 3, true).unwrap();
        assert_eq!(got.bands, 3);
        // Pixel 0 -> exact tuple from s2 (52, 152, 15)
        assert_eq!([got.values[0], got.values[3], got.values[6]], [52.0, 152.0, 15.0]);
        // Pixel 1 -> exact tie broken toward earliest scene s0 (10, 20, 30)
        assert_eq!([got.values[1], got.values[4], got.values[7]], [10.0, 20.0, 30.0]);
        // Pixel 2 -> partial nodata -> all NaN
        assert!(got.values[2].is_nan() && got.values[5].is_nan() && got.values[8].is_nan());
    }

    #[test]
    fn quality_high_and_low_stream_in_o1_and_validate_expr() {
        // 2 bands [Red, NIR], 2 pixels, 3 scenes:
        // Pixel 0:
        //   s0: (Red=100, NIR=110) -> NDVI = 10/210 = 0.0476
        //   s1: (Red=50,  NIR=250) -> NDVI = 200/300 = 0.6667 (highest NDVI)
        //   s2: (Red=900, NIR=900) -> NDVI = 0.0 (bright cloud, lowest NDVI)
        // Pixel 1:
        //   s0: (Red=NaN, NIR=200) -> quality score NaN
        //   s1: (Red=40,  NIR=80)  -> NDVI = 40/120 = 0.3333
        //   s2: (Red=40,  NIR=80)  -> tie -> s1 wins!
        let scenes = [
            scene(&[100.0, N,    110.0, 200.0]),
            scene(&[50.0,  40.0, 250.0,  80.0]),
            scene(&[900.0, 40.0, 900.0,  80.0]),
        ];
        let mut fold = Fold::<f32>::try_new(
            Selection::QualityHigh,
            2,
            2,
            Some("(b2-b1)/(b2+b1)"),
        )
        .unwrap();
        for s in &scenes {
            fold.add_le_bytes(s, true);
        }
        let got_high = fold.finish().unwrap();
        assert_eq!([got_high.values[0], got_high.values[2]], [50.0, 250.0]);
        assert_eq!([got_high.values[1], got_high.values[3]], [40.0, 80.0]);

        // quality_low picks scene with min b1=50!
        let mut qlow =
            Fold::<f32>::try_new(Selection::QualityLow, 2, 2, Some("b1")).unwrap();
        for s in &scenes {
            qlow.add_le_bytes(s, true);
        }
        let got_low = qlow.finish().unwrap();
        assert_eq!([got_low.values[0], got_low.values[2]], [50.0, 250.0]);

        // Validation guards: missing quality_expr, mismatched selection, out-of-range band, multi-part expr.
        assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, None).is_err());
        assert!(Fold::<f32>::try_new(Selection::Mean, 2, 1, Some("b1")).is_err());
        assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, Some("b3")).is_err());
        assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, Some("b1;b2")).is_err());

        // f64 precision in quality_expr distinguishes scores that would collide in f32.
        let mut fold_f64 =
            Fold::<f64>::try_new(Selection::QualityHigh, 2, 1, Some("b1")).unwrap();
        let base = 1_000_000_000.0_f64;
        let slightly_higher = base + 1e-3;
        fold_f64.add([base, 1.0].into_iter(), false);
        fold_f64.add([slightly_higher, 2.0].into_iter(), false);
        fold_f64.add([f64::NAN, 3.0].into_iter(), false);
        let got_f64 = fold_f64.finish().unwrap();
        assert_eq!(got_f64.values, vec![slightly_higher, 2.0]);
    }

    #[test]
    fn fold_set_non_integer_prevents_order_dependent_truncation() {
        // Scene 0 is integer (1.0), scene 1 is float (2.5); mean must be 1.75 in both orders.
        let mut int_first = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
        int_first.add([1.0f32].into_iter(), true);
        int_first.add([2.5f32].into_iter(), false);
        let got_int_first = int_first.finish().unwrap();

        let mut float_first = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
        float_first.add([2.5f32].into_iter(), false);
        float_first.add([1.0f32].into_iter(), true);
        let got_float_first = float_first.finish().unwrap();

        assert_eq!(got_int_first.values, vec![1.75]);
        assert_eq!(got_int_first.values, got_float_first.values);
    }

    #[test]
    fn quality_raw_score_skips_all_nan_output_pixels() {
        // Case 1: expression=(b1-b2)/(b1+b2), quality_expr=b1, quality_low.
        // Scene 1: raw (0, 0) -> output NaN, raw score 0 (would beat 3 if not skipped).
        // Scene 2: raw (3, 1) -> output 0.5, raw score 3 -> must win!
        let mut fold_planes = Fold::<f32>::try_new_with_score_bands(
            Selection::QualityLow,
            1,
            2,
            1,
            Some("b1"),
        )
        .unwrap();
        fold_planes.add_with_score_planes([f32::NAN].into_iter(), &[0.0, 0.0], false);
        fold_planes.add_with_score_planes([0.5].into_iter(), &[3.0, 1.0], false);
        let got_planes = fold_planes.finish().unwrap();
        assert!((got_planes.values[0] - 0.5).abs() < 1e-6, "got {:?}", got_planes.values);

        let mut fold_slices = Fold::<f32>::try_new_with_score_bands(
            Selection::QualityLow,
            1,
            2,
            1,
            Some("b1"),
        )
        .unwrap();
        fold_slices.add_with_score_slices(
            [f32::NAN].into_iter(),
            &[&[0.0f32][..], &[0.0][..]],
            false,
        );
        fold_slices.add_with_score_slices([0.5].into_iter(), &[&[3.0f32][..], &[1.0][..]], false);
        let got_slices = fold_slices.finish().unwrap();
        assert!((got_slices.values[0] - 0.5).abs() < 1e-6, "got {:?}", got_slices.values);

        // Case 2: expression=b1, quality_expr=b2, quality_high where b1 is nodata (NaN).
        // Scene 1: raw (NaN, 90) -> output NaN, raw score 90 (would beat 10 if not skipped).
        // Scene 2: raw (80, 10)  -> output 80, raw score 10 -> must win!
        let mut fold_nodata_planes = Fold::<f32>::try_new_with_score_bands(
            Selection::QualityHigh,
            1,
            2,
            1,
            Some("b2"),
        )
        .unwrap();
        fold_nodata_planes.add_with_score_planes([f32::NAN].into_iter(), &[f32::NAN, 90.0], false);
        fold_nodata_planes.add_with_score_planes([80.0].into_iter(), &[80.0, 10.0], false);
        let got_nd_planes = fold_nodata_planes.finish().unwrap();
        assert!((got_nd_planes.values[0] - 80.0).abs() < 1e-6, "got {:?}", got_nd_planes.values);

        let mut fold_nodata_slices = Fold::<f32>::try_new_with_score_bands(
            Selection::QualityHigh,
            1,
            2,
            1,
            Some("b2"),
        )
        .unwrap();
        fold_nodata_slices.add_with_score_slices(
            [f32::NAN].into_iter(),
            &[&[f32::NAN][..], &[90.0f32][..]],
            false,
        );
        fold_nodata_slices.add_with_score_slices(
            [80.0].into_iter(),
            &[&[80.0f32][..], &[10.0][..]],
            false,
        );
        let got_nd_slices = fold_nodata_slices.finish().unwrap();
        assert!((got_nd_slices.values[0] - 80.0).abs() < 1e-6, "got {:?}", got_nd_slices.values);
    }

    #[test]
    fn quantile_linear_does_not_overflow_extreme_midpoints() {
        let l = 2.0f64.powi(1023);
        assert_eq!(quantile_linear(&mut [l, l], 0.5), l);
        assert_eq!(quantile_linear(&mut [-l, l], 0.5), 0.0);
        assert_eq!(quantile_linear(&mut [-l, l], 0.25), -0.5 * l);
    }
}
