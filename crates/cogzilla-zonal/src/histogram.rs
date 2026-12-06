//! `numpy.histogram` as rio-tiler's `get_array_statistics` calls it, shared by every
//! statistics route so their bin edges and bin counts agree with TiTiler's.
//!
//! - Equal bins: the edges are `numpy.linspace(first, last, n + 1)`, i.e. `k * ((last - first) / n)
//!   + first` with the last edge set to `last` exactly. `first, last` are the request's `range`, or
//!   else the data's least and greatest values, widened to `first - 0.5 .. last + 0.5` when they are
//!   equal (and `0 .. 1` when there is no data).
//! - numpy works the edges in the data's type when that is float32 (`linspace(..., dtype=float32)`)
//!   and in float64 otherwise. Between the data's own float32 least and greatest values the step and
//!   every edge are float32 arithmetic; between a range given in the request (Python floats) the
//!   edges are worked in float64 and cast to float32.
//! - A value lands in bin `i` when `edges[i] <= v < edges[i + 1]`, the last bin also holding a value
//!   equal to its upper edge; values outside `edges[0] ..= edges[n]` are dropped. This is what
//!   numpy's index estimate settles to after its correction against the edges, and it is the rule
//!   for custom edges (`bins` given as a list), where `range` is ignored.

use std::ops::Range;

/// The type numpy builds equal-width bin edges in: float32 for float32 data, float64 for any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistDtype {
    Float32,
    Float64,
}

impl HistDtype {
    /// The edge type numpy uses for a band read with this sample type. rio-tiler casts a band to
    /// float32 when it applies scales and offsets, so an unscaled band of any type is float32.
    pub fn for_sample_type(st: cogzilla_raster::SampleType, unscale: bool) -> Self {
        if st == cogzilla_raster::SampleType::Float32
            || (unscale && st != cogzilla_raster::SampleType::Float64)
        {
            Self::Float32
        } else {
            Self::Float64
        }
    }

    /// The edge type for an expression's values: numexpr keeps float32 bands in float32 unless a
    /// float literal (a float64 constant) promotes the result; any other bands give float64.
    pub fn for_expression(expr: &str, bands: Self) -> Self {
        if bands == Self::Float32 && !has_float_literal(expr) {
            Self::Float32
        } else {
            Self::Float64
        }
    }

    /// The edge type for values whose source type is not known: whole numbers are taken to be an
    /// integer band (float64 edges), anything else a float32 band.
    pub fn infer(values: impl IntoIterator<Item = f32>) -> Self {
        if values.into_iter().all(|v| !v.is_finite() || v.fract() == 0.0) {
            Self::Float64
        } else {
            Self::Float32
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
}

impl std::fmt::Display for HistDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for HistDtype {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => Ok(Self::Float32),
            "float64" | "f64" => Ok(Self::Float64),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown histogram dtype '{s}' (expected one of: float32, float64)"
            ))),
        }
    }
}

/// Whether `expr` holds a number written as a float (`0.5`, `.5`, `2.`, `1e3`), not counting the
/// digits of names such as `b1`.
fn has_float_literal(expr: &str) -> bool {
    let b = expr.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            // A name: skip it with its digits.
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' {
                return true;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    return true;
                }
            }
            continue;
        }
        i += 1;
    }
    false
}

/// The bin edges `numpy.histogram` makes. `custom` edges (two or more) are returned as given;
/// otherwise `bins` equal bins span `range`, or the data's `min ..= max` (`None` when there is no
/// data). Generated edges must be finite and strictly increasing after rounding to the
/// requested precision. Returns an error if the range cannot accommodate that many bins.
pub fn bin_edges(
    bins: usize,
    custom: Option<&[f64]>,
    range: Option<(f64, f64)>,
    data_min_max: Option<(f64, f64)>,
    dtype: HistDtype,
) -> Result<Vec<f64>, crate::ZonalError> {
    if let Some(edges) = custom
        && edges.len() >= 2
    {
        return Ok(edges.to_vec());
    }
    let n = bins.max(1);
    let (mut first, mut last) = range.or(data_min_max).unwrap_or((0.0, 1.0));
    let native_f32 = dtype == HistDtype::Float32 && range.is_none() && data_min_max.is_some();
    if native_f32 {
        first = f64::from(first as f32);
        last = f64::from(last as f32);
    }
    let was_constant = first == last;
    if was_constant {
        first -= 0.5;
        last += 0.5;
    }
    let step32 = (last as f32 - first as f32) / n as f32;
    let step = (last - first) / n as f64;
    let cast = |v: f64| {
        if dtype == HistDtype::Float32 && first.abs().max(last.abs()) <= f64::from(f32::MAX) {
            f64::from(v as f32)
        } else {
            v
        }
    };
    if was_constant && first == last {
        let edge = cast(first);
        if edge.is_finite() {
            return Ok(vec![edge; n + 1]);
        }
    }
    let make_edges = |native: bool| {
        (0..=n).map(|k| {
            if k == n {
                cast(last)
            } else if native {
                f64::from(k as f32 * step32 + first as f32)
            } else if step.is_normal() {
                cast(k as f64 * step + first)
            } else {
                let t = k as f64 / n as f64;
                cast(if (last - first).is_finite() {
                    first + t * (last - first)
                } else {
                    first * (1.0 - t) + last * t
                })
            }
        }).collect::<Vec<_>>()
    };
    let increasing = |e: &[f64]| e.iter().all(|x| x.is_finite()) && e.windows(2).all(|w| w[0] < w[1]);
    // Preserve NumPy float32 rounding on ordinary ranges. A rounded step can
    // collapse or overshoot the last bins even when all edges are representable.
    if native_f32 && step32.is_normal() {
        let edges = make_edges(true);
        if increasing(&edges) {
            return Ok(edges);
        }
    }
    let edges = make_edges(false);
    if increasing(&edges) {
        Ok(edges)
    } else {
        Err(crate::ZonalError::BadRequest(format!(
            "{n} distinct histogram bins cannot be represented between {first} and {last} in {dtype}"
        )))
    }
}

/// The bin of `v` among `edges` (two or more, increasing), or `None` when `v` is outside them.
#[inline]
pub fn bin_of(edges: &[f64], v: f64) -> Option<usize> {
    let n = edges.len().checked_sub(1).filter(|&n| n > 0)?;
    if !(v >= edges[0] && v <= edges[n]) {
        return None;
    }
    Some(edges[1..n].partition_point(|&e| e <= v))
}

/// [`bin_of`] for values that arrive in ascending order: a pointer walks up the edges instead of
/// searching them for each value.
#[derive(Debug)]
pub struct AscendingBins<'a> {
    edges: &'a [f64],
    bin: usize,
}

impl<'a> AscendingBins<'a> {
    pub fn new(edges: &'a [f64]) -> Self {
        Self { edges, bin: 0 }
    }

    /// The bin of `v`, which is not below any value given before.
    #[inline]
    pub fn bin_of(&mut self, v: f64) -> Option<usize> {
        let n = self.edges.len().checked_sub(1).filter(|&n| n > 0)?;
        if !(v >= self.edges[0] && v <= self.edges[n]) {
            return None;
        }
        while self.bin + 1 < n && v >= self.edges[self.bin + 1] {
            self.bin += 1;
        }
        Some(self.bin)
    }
}

/// [`bin_of`] for values in any order, as numpy finds it: a first guess from the edges' even
/// spacing, then moved to the edges that hold the value (exact for any increasing edges).
#[derive(Debug)]
pub struct Binner<'a> {
    edges: &'a [f64],
    n: usize,
    scale: f64,
}

impl<'a> Binner<'a> {
    pub fn new(edges: &'a [f64]) -> Self {
        let n = edges.len().saturating_sub(1);
        let span = if n > 0 { edges[n] - edges[0] } else { 0.0 };
        let scale = if span > 0.0 && span.is_finite() { n as f64 / span } else { 0.0 };
        Self { edges, n, scale }
    }

    #[inline]
    pub fn bin_of(&self, v: f64) -> Option<usize> {
        let (e, n) = (self.edges, self.n);
        if n == 0 || !(v >= e[0] && v <= e[n]) {
            return None;
        }
        let mut i = (((v - e[0]) * self.scale) as usize).min(n - 1);
        while i > 0 && v < e[i] {
            i -= 1;
        }
        while i + 1 < n && v >= e[i + 1] {
            i += 1;
        }
        Some(i)
    }
}

/// numpy's histogram counts of `values` in any order (non-finite values skipped), split over a
/// few threads when there are many.
pub fn unsorted_counts(values: &[f32], edges: &[f64]) -> Vec<u64> {
    let n = edges.len().saturating_sub(1);
    let count = |chunk: &[f32]| {
        let binner = Binner::new(edges);
        let mut counts = vec![0u64; n];
        for &v in chunk {
            if let Some(b) = binner.bin_of(v as f64) {
                counts[b] += 1;
            }
        }
        counts
    };
    #[cfg(not(target_arch = "wasm32"))]
    if values.len() >= 1 << 18 {
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get().clamp(2, 8));
        let chunk = values.len().div_ceil(threads);
        return std::thread::scope(|s| {
            let parts: Vec<_> = values.chunks(chunk).map(|c| s.spawn(move || count(c))).collect();
            let mut total = vec![0u64; n];
            for p in parts {
                for (t, c) in total.iter_mut().zip(p.join().unwrap_or_default()) {
                    *t += c;
                }
            }
            total
        });
    }
    count(values)
}

/// [`unsorted_counts`] with each value counted by its weight, values whose weight is not above
/// `min_weight` left out.
pub fn unsorted_weighted_counts(values: &[f32], weights: &[f64], min_weight: f64, edges: &[f64]) -> Vec<f64> {
    let binner = Binner::new(edges);
    let mut counts = vec![0.0f64; edges.len().saturating_sub(1)];
    for (&v, &w) in values.iter().zip(weights) {
        if w > min_weight
            && let Some(b) = binner.bin_of(v as f64)
        {
            counts[b] += w;
        }
    }
    counts
}

/// For values sorted ascending, the index range of the values in each bin of `edges`.
pub fn sorted_bin_ranges<T>(sorted: &[T], edges: &[f64], value: impl Fn(&T) -> f64) -> Vec<Range<usize>> {
    let n = edges.len().saturating_sub(1);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut start = sorted.partition_point(|t| value(t) < edges[0]);
    for bin in 0..n {
        let hi = edges[bin + 1];
        let rest = &sorted[start..];
        let end = start
            + if bin + 1 < n {
                rest.partition_point(|t| value(t) < hi)
            } else {
                rest.partition_point(|t| value(t) <= hi)
            };
        out.push(start..end);
        start = end;
    }
    out
}

#[cfg(test)]
mod tests;
