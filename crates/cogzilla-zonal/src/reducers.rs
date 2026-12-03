//! Weighted zonal statistics reducers, radix sort, streaming Welford accumulator,
//! and pre-rendered grid exact polygon statistics.

use cogzilla_proj::CrsModel;

use crate::band_stats::{
    BandHistogram, BandStats, StatCount, StatScalar, StatsOptions, compute_f32_band_stats,
    f32_to_sortable_u32, format_category_key, radix_sort_by_u32, sortable_u32_to_f32,
};
pub use crate::band_stats::sort_f32_radix;
use crate::coverage::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, RingToPixelOpts, ZonalGeomKind,
    densify_ring_lonlat_to_pixel, polygon_total_area_px, polygon_union_area_px, lon_period_px, PlanarParts,
    rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m, ring_lon_shifts, snap_near_int,
};
use crate::histogram::{HistDtype, sorted_bin_ranges};
use crate::polygon::PolygonMask;

/// Ordered finite `f64` wrapper for exact categorical keying (normalizing `-0.0` to `+0.0`).
#[derive(Debug, Clone, Copy)]
struct OrderedF64(f64);

impl OrderedF64 {
    #[inline]
    fn new(v: f64) -> Self {
        Self(if v == 0.0 { 0.0 } else { v })
    }
}

impl PartialEq for OrderedF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrderedF64 {}
impl PartialOrd for OrderedF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}


fn radix_sort_u32(data: &mut [u32]) {
    radix_sort_by_u32(data, |&k| k);
}

fn radix_sort_u32_f64(data: &mut [(u32, f64)]) {
    radix_sort_by_u32(data, |&(k, _)| k);
}

fn radix_sort_u32_f64_f64(data: &mut [(u32, f64, f64)]) {
    radix_sort_by_u32(data, |&(k, _, _)| k);
}

#[inline(always)]
fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

#[inline(always)]
fn sortable_u64_to_f64(k: u64) -> f64 {
    let mask = (((k ^ 0x8000_0000_0000_0000) as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    f64::from_bits(k ^ mask)
}

trait ZonalSample: Copy {
    type SortKey: Copy + Eq;
    fn to_f64(self) -> f64;
    fn to_sort_key(self) -> Self::SortKey;
    fn sort_key_to_f64(k: Self::SortKey) -> f64;
    fn sort_keys(keys: &mut [Self::SortKey]);
    fn sort_cov_vals(items: &mut [(Self::SortKey, f64)]);
    fn sort_weighted_vals(items: &mut [(Self::SortKey, f64, f64)]);
}

impl ZonalSample for f32 {
    type SortKey = u32;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn to_sort_key(self) -> u32 {
        f32_to_sortable_u32(self)
    }
    #[inline(always)]
    fn sort_key_to_f64(k: u32) -> f64 {
        sortable_u32_to_f32(k) as f64
    }
    #[inline]
    fn sort_keys(keys: &mut [u32]) {
        radix_sort_u32(keys);
    }
    #[inline]
    fn sort_cov_vals(items: &mut [(u32, f64)]) {
        radix_sort_u32_f64(items);
    }
    #[inline]
    fn sort_weighted_vals(items: &mut [(u32, f64, f64)]) {
        radix_sort_u32_f64_f64(items);
    }
}

impl ZonalSample for f64 {
    type SortKey = u64;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn to_sort_key(self) -> u64 {
        f64_to_sortable_u64(self)
    }
    #[inline(always)]
    fn sort_key_to_f64(k: u64) -> f64 {
        sortable_u64_to_f64(k)
    }
    #[inline]
    fn sort_keys(keys: &mut [u64]) {
        keys.sort_unstable();
    }
    #[inline]
    fn sort_cov_vals(items: &mut [(u64, f64)]) {
        items.sort_unstable_by_key(|&(k, _)| k);
    }
    #[inline]
    fn sort_weighted_vals(items: &mut [(u64, f64, f64)]) {
        items.sort_unstable_by_key(|&(k, _, _)| k);
    }
}

/// Borrowed geometry kind and required physical measures for weighted zonal reduction.
///
/// Carrying per-cell physical lengths (`line_len_m`) inside [`Self::Line`] makes it impossible
/// for a caller to omit them and silently publish pixel-space coverage as physical metres.
#[derive(Debug, Clone, Copy)]
pub enum WeightedGeom<'a> {
    Polygon {
        area_model: &'a PixelAreaModel,
        total_area_px: Option<f64>,
    },
    Line {
        /// Per-cell physical line lengths in metres (length `win_w * win_h`).
        line_len_m: &'a [f64],
    },
    Point,
}

impl WeightedGeom<'_> {
    #[inline]
    pub fn kind(&self) -> ZonalGeomKind {
        match self {
            Self::Polygon { .. } => ZonalGeomKind::Polygon,
            Self::Line { .. } => ZonalGeomKind::Line,
            Self::Point => ZonalGeomKind::Point,
        }
    }

    #[inline]
    pub fn total_poly_area_px(&self) -> Option<f64> {
        match self {
            Self::Polygon { total_area_px, .. } => *total_area_px,
            Self::Line { .. } | Self::Point => None,
        }
    }
}

/// Owned geometry kind and required physical measures for a prepared zonal window.
///
/// Carrying per-cell physical lengths (`line_len_m`) inside [`Self::Line`] guarantees that
/// prepared line zones always hold physical metre lengths rather than falling back to
/// pixel-space coverage.
#[derive(Debug, Clone)]
pub enum PreparedZonalGeom {
    Polygon {
        area_model: PixelAreaModel,
        total_area_px: Option<f64>,
    },
    Line {
        /// Per-cell physical line lengths in metres (length `win_w * win_h`).
        line_len_m: Vec<f64>,
    },
    Point,
}

impl PreparedZonalGeom {
    #[inline]
    pub fn kind(&self) -> ZonalGeomKind {
        match self {
            Self::Polygon { .. } => ZonalGeomKind::Polygon,
            Self::Line { .. } => ZonalGeomKind::Line,
            Self::Point => ZonalGeomKind::Point,
        }
    }

    #[inline]
    pub fn total_poly_area_px(&self) -> Option<f64> {
        match self {
            Self::Polygon { total_area_px, .. } => *total_area_px,
            Self::Line { .. } | Self::Point => None,
        }
    }

    #[inline]
    pub fn as_weighted_geom(&self) -> WeightedGeom<'_> {
        match self {
            Self::Polygon {
                area_model,
                total_area_px,
            } => WeightedGeom::Polygon {
                area_model,
                total_area_px: *total_area_px,
            },
            Self::Line { line_len_m } => WeightedGeom::Line {
                line_len_m: line_len_m.as_slice(),
            },
            Self::Point => WeightedGeom::Point,
        }
    }
}

/// Typed-geometry, weighting, and statistics configuration for weighted zonal band reducers
/// ([`compute_typed_weighted_band_stats`] and [`compute_typed_weighted_f64_band_stats`]).
#[derive(Debug, Clone, Copy)]
pub struct TypedWeightedStatsParams<'a> {
    pub cov: &'a [f64],
    pub win_w: usize,
    pub win_h: usize,
    pub geom: WeightedGeom<'a>,
    pub area_weighted: bool,
    pub description: &'a str,
    pub opts: &'a StatsOptions,
}

/// Geometry, weighting, and statistics configuration for weighted zonal band reducers
/// ([`compute_weighted_band_stats_with_params`] and [`compute_weighted_f64_band_stats_with_params`]).
///
/// Kept backwards-compatible as an adapter over [`TypedWeightedStatsParams`].
#[derive(Debug, Clone, Copy)]
pub struct WeightedStatsParams<'a> {
    pub cov: &'a [f64],
    pub win_w: usize,
    pub win_h: usize,
    pub area_model: &'a PixelAreaModel,
    pub area_weighted: bool,
    pub geom_kind: ZonalGeomKind,
    pub line_len_m: Option<&'a [f64]>,
    pub total_geom_area_px: Option<f64>,
    pub description: &'a str,
    pub opts: &'a StatsOptions,
}

impl<'a> WeightedStatsParams<'a> {
    /// Convert this legacy parameter bundle into [`TypedWeightedStatsParams`].
    ///
    /// For [`ZonalGeomKind::Line`], when `line_len_m` is `None`, falls back to `cov` as the
    /// per-cell length slice and disables physical-length weighting to preserve legacy behavior.
    #[inline]
    pub fn to_typed(&self) -> TypedWeightedStatsParams<'a> {
        let geom = match self.geom_kind {
            ZonalGeomKind::Polygon => WeightedGeom::Polygon {
                area_model: self.area_model,
                total_area_px: self.total_geom_area_px,
            },
            ZonalGeomKind::Line => WeightedGeom::Line {
                line_len_m: self.line_len_m.unwrap_or(self.cov),
            },
            ZonalGeomKind::Point => WeightedGeom::Point,
        };
        TypedWeightedStatsParams {
            cov: self.cov,
            win_w: self.win_w,
            win_h: self.win_h,
            geom,
            area_weighted: self.area_weighted
                && (self.geom_kind != ZonalGeomKind::Line || self.line_len_m.is_some()),
            description: self.description,
            opts: self.opts,
        }
    }
}

/// Compute weighted zonal statistics for `f32` pixels using a [`TypedWeightedStatsParams`] bundle.
pub fn compute_typed_weighted_band_stats(
    pixels: &[f32],
    params: &TypedWeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

/// Compute weighted zonal statistics for `f64` pixels using a [`TypedWeightedStatsParams`] bundle,
/// preserving full 64-bit precision for `Int32`/`Uint32`/`Int64`/`Uint64`/`Float64` rasters.
pub fn compute_typed_weighted_f64_band_stats(
    pixels: &[f64],
    params: &TypedWeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

/// Compute weighted zonal statistics for `f32` pixels using a [`WeightedStatsParams`] bundle.
///
/// Semantics:
/// - `count`: sum of pixel coverage fractions (equals true area in pixels).
/// - `sum`: coverage-weighted sum of valid pixel values (`sum(cov_i * v_i)`).
/// - `area`: ellipsoidal ground area (m²) covered by valid data (`sum(cov_i * area_px_i)`).
/// - `mean`, `std`, `median`, `percentiles`, `histogram`: weighted by `w_i = cov_i * area_px_i`
///   when `area_weighted == true` (short-circuited to `cov_i` when `area_model.is_constant()`),
///   or `w_i = cov_i` when `area_weighted == false`.
/// - `min`, `max`, `unique`, `majority`, `minority`: over valid pixels with `cov > 0`.
/// - `valid_pixels`, `masked_pixels`, `valid_percent`: counts of pixels with `cov > 0`.
pub fn compute_weighted_band_stats_with_params(
    pixels: &[f32],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, &params.to_typed())
}

/// Compute weighted zonal statistics for `f64` pixels using a [`WeightedStatsParams`] bundle,
/// preserving full 64-bit precision for `Int32`/`Uint32`/`Int64`/`Uint64`/`Float64` rasters.
pub fn compute_weighted_f64_band_stats_with_params(
    pixels: &[f64],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, &params.to_typed())
}

fn compute_weighted_band_stats_inner<T: ZonalSample>(
    pixels: &[T],
    params: &TypedWeightedStatsParams<'_>,
) -> serde_json::Value {
    let &TypedWeightedStatsParams {
        cov,
        win_w,
        win_h,
        geom,
        area_weighted,
        description,
        opts,
    } = params;
    let total = win_w * win_h;
    if let WeightedGeom::Line { line_len_m } = geom {
        assert!(
            line_len_m.len() >= total,
            "WeightedGeom::Line requires physical line_len_m of length >= {total}, got {}",
            line_len_m.len()
        );
    }
    let geom_kind = geom.kind();
    let total_geom_area_px = geom.total_poly_area_px();
    let use_area_w = matches!(geom, WeightedGeom::Polygon { area_model, .. } if area_weighted && !area_model.is_constant());
    let const_poly_area = match geom {
        WeightedGeom::Polygon { area_model, .. } if area_model.is_constant() => {
            Some(area_model.area_at(0, 0))
        }
        _ => None,
    };
    let w_eq_c = !(use_area_w || (geom_kind == ZonalGeomKind::Line && area_weighted));
    let is_categorical =
        opts.categorical || opts.categories.as_ref().is_some_and(|c| !c.is_empty());

    let mut valid_pixels = 0usize;
    let mut masked_pixels = 0usize;
    let mut valid_pixels_all = 0usize;
    let mut masked_pixels_all = 0usize;
    let mut count_cov = 0.0_f64;
    let mut sum_cov = 0.0_f64;
    let mut area_valid_m2 = 0.0_f64;
    let mut length_valid_m = 0.0_f64;
    let mut w_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v_all = f64::INFINITY;
    let mut max_v_all = f64::NEG_INFINITY;

    // Compact value storage sized to the exact number of covered pixels (`cov > COV_EPS`),
    // avoiding huge transient over-allocation on sparse lines/points spanning large windows.
    let est_cap = cov.iter().filter(|&&c| c > COV_EPS).count();
    let mut unit_keys: Vec<T::SortKey> = if w_eq_c {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };
    let mut cov_vals: Vec<(T::SortKey, f64)> = Vec::new();
    let mut weighted_vals: Vec<(T::SortKey, f64, f64)> = if !w_eq_c {
        Vec::with_capacity(est_cap)
    } else {
        Vec::new()
    };
    let mut all_unit = w_eq_c;

    // Exact f64 key -> `(coverage_sum, area_m2_sum)` for categorical stats (T2 + T4)
    let mut cat_map: std::collections::BTreeMap<OrderedF64, (f64, f64)> =
        std::collections::BTreeMap::new();
    let mut cat_map_all: std::collections::BTreeMap<OrderedF64, (f64, f64)> =
        std::collections::BTreeMap::new();

    if w_eq_c {
        for i in 0..total {
            let c = cov[i];
            if c <= COV_EPS {
                continue;
            }
            let in_pixel_set = c > PIXEL_SET_EPS;
            let vs = pixels[i];
            let vf = vs.to_f64();
            if !vf.is_finite() {
                masked_pixels_all += 1;
                if in_pixel_set {
                    masked_pixels += 1;
                }
                continue;
            }
            let key_k = vs.to_sort_key();
            match geom {
                WeightedGeom::Polygon { area_model, .. } if const_poly_area.is_none() => {
                    let dy = i / win_w;
                    let dx = i - dy * win_w;
                    area_valid_m2 += c * area_model.area_at(dx, dy);
                }
                WeightedGeom::Line { line_len_m } => {
                    length_valid_m += line_len_m[i];
                }
                _ => {}
            }
            valid_pixels_all += 1;
            count_cov += c;
            sum_cov += c * vf;
            if vf < min_v_all {
                min_v_all = vf;
            }
            if vf > max_v_all {
                max_v_all = vf;
            }
            if in_pixel_set {
                valid_pixels += 1;
                if vf < min_v {
                    min_v = vf;
                }
                if vf > max_v {
                    max_v = vf;
                }
            }
            if all_unit {
                if c == 1.0 {
                    unit_keys.push(key_k);
                } else {
                    all_unit = false;
                    cov_vals.reserve(est_cap.max(unit_keys.len() + 1));
                    for &uk in &unit_keys {
                        cov_vals.push((uk, 1.0));
                    }
                    unit_keys.clear();
                    unit_keys.shrink_to_fit();
                    cov_vals.push((key_k, c));
                }
            } else {
                cov_vals.push((key_k, c));
            }
            if is_categorical {
                let cell_area_m2 = if let Some(a_px) = const_poly_area {
                    c * a_px
                } else if let WeightedGeom::Polygon { area_model, .. } = geom {
                    let dy = i / win_w;
                    let dx = i - dy * win_w;
                    c * area_model.area_at(dx, dy)
                } else {
                    0.0
                };
                let key = OrderedF64::new(vf);
                if in_pixel_set {
                    let entry = cat_map.entry(key).or_insert((0.0, 0.0));
                    entry.0 += c;
                    entry.1 += cell_area_m2;
                } else if valid_pixels == 0 {
                    let entry = cat_map_all.entry(key).or_insert((0.0, 0.0));
                    entry.0 += c;
                    entry.1 += cell_area_m2;
                }
            }
        }
        w_total = count_cov;
        w_sum = sum_cov;
        if let Some(a_px) = const_poly_area {
            area_valid_m2 = count_cov * a_px;
        }
    } else {
        for dy in 0..win_h {
            let row_off = dy * win_w;
            for dx in 0..win_w {
                let i = row_off + dx;
                let c = cov[i];
                if c <= COV_EPS {
                    continue;
                }
                let in_pixel_set = c > PIXEL_SET_EPS;
                let vs = pixels[i];
                let vf = vs.to_f64();
                if !vf.is_finite() {
                    masked_pixels_all += 1;
                    if in_pixel_set {
                        masked_pixels += 1;
                    }
                    continue;
                }
                let mut cell_area_m2 = 0.0_f64;
                let w = match geom {
                    WeightedGeom::Polygon { area_model, .. } => {
                        let a_px = area_model.area_at(dx, dy);
                        cell_area_m2 = c * a_px;
                        area_valid_m2 += cell_area_m2;
                        if use_area_w { cell_area_m2 } else { c }
                    }
                    WeightedGeom::Line { line_len_m } => {
                        let lm = line_len_m[i];
                        length_valid_m += lm;
                        if area_weighted { lm } else { c }
                    }
                    WeightedGeom::Point => c,
                };
                valid_pixels_all += 1;
                count_cov += c;
                sum_cov += c * vf;
                w_total += w;
                w_sum += w * vf;
                if vf < min_v_all {
                    min_v_all = vf;
                }
                if vf > max_v_all {
                    max_v_all = vf;
                }
                if in_pixel_set {
                    valid_pixels += 1;
                    if vf < min_v {
                        min_v = vf;
                    }
                    if vf > max_v {
                        max_v = vf;
                    }
                }
                weighted_vals.push((vs.to_sort_key(), w, c));
                if is_categorical {
                    let key = OrderedF64::new(vf);
                    if in_pixel_set {
                        let entry = cat_map.entry(key).or_insert((0.0, 0.0));
                        entry.0 += c;
                        entry.1 += cell_area_m2;
                    } else if valid_pixels == 0 {
                        let entry = cat_map_all.entry(key).or_insert((0.0, 0.0));
                        entry.0 += c;
                        entry.1 += cell_area_m2;
                    }
                }
            }
        }
    }

    // If a microscopic sub-pixel polygon had all pixels with `COV_EPS < c <= PIXEL_SET_EPS`,
    // fall back to the `COV_EPS` pixel set so valid_pixels/min/max are still populated.
    let use_set_eps = valid_pixels > 0;
    if !use_set_eps {
        valid_pixels = valid_pixels_all;
        masked_pixels = masked_pixels_all;
        min_v = min_v_all;
        max_v = max_v_all;
        if cat_map.is_empty() {
            cat_map = cat_map_all;
        }
    }

    if valid_pixels == 0 || w_total <= 0.0 {
        let masked_out = total_geom_area_px
            .filter(|&a| a > COV_EPS)
            .unwrap_or(masked_pixels as f64);
        let dtype = opts.hist_dtype.unwrap_or(HistDtype::Float64);
        let mut bs = BandStats::empty(
            StatCount::Float(masked_out),
            Some(description.to_string()),
            opts,
            dtype,
        );
        match geom_kind {
            ZonalGeomKind::Polygon => bs.area = Some(Some(0.0)),
            ZonalGeomKind::Line => {
                bs.area = Some(None);
                bs.length = Some(0.0);
            }
            ZonalGeomKind::Point => bs.area = Some(None),
        }
        return bs.to_json();
    }

    let mean = w_sum / w_total;
    let var_acc = if all_unit {
        let mut acc = 0.0_f64;
        for &k in &unit_keys {
            let d = T::sort_key_to_f64(k) - mean;
            acc += d * d;
        }
        acc
    } else if w_eq_c {
        let mut acc = 0.0_f64;
        for &(k, c) in &cov_vals {
            let d = T::sort_key_to_f64(k) - mean;
            acc += c * d * d;
        }
        acc
    } else {
        let mut acc = 0.0_f64;
        for &(k, w, _) in &weighted_vals {
            let d = T::sort_key_to_f64(k) - mean;
            acc += w * d * d;
        }
        acc
    };
    let std = (var_acc / w_total).max(0.0).sqrt();

    let (valid_percent, masked_pixels_out) =
        weighted_valid_percent_and_masked(count_cov, valid_pixels, masked_pixels, total_geom_area_px);

    // Sort once for weighted quantiles, unique count, majority/minority, and histogram.
    if all_unit {
        T::sort_keys(&mut unit_keys);
    } else if w_eq_c {
        T::sort_cov_vals(&mut cov_vals);
    } else {
        T::sort_weighted_vals(&mut weighted_vals);
    }

    // Weighted quantile helper (linear interpolation on weighted midpoint CDF).
    let weighted_quantile = |pct: f64| -> f64 {
        let q = (pct / 100.0).clamp(0.0, 1.0);
        if all_unit {
            let n = unit_keys.len();
            if n == 1 {
                return T::sort_key_to_f64(unit_keys[0]);
            }
            let pos = q * (n as f64) - 0.5;
            if pos <= 0.0 {
                return T::sort_key_to_f64(unit_keys[0]);
            }
            if pos >= (n - 1) as f64 {
                return T::sort_key_to_f64(unit_keys[n - 1]);
            }
            let lo = pos.floor() as usize;
            let frac = pos - (lo as f64);
            let v0 = T::sort_key_to_f64(unit_keys[lo]);
            let v1 = T::sort_key_to_f64(unit_keys[lo + 1]);
            return v0 + frac * (v1 - v0);
        }
        let target = q * w_total;
        let mut cum = 0.0_f64;
        let mut prev_mid = 0.0_f64;
        if w_eq_c {
            if cov_vals.len() == 1 {
                return T::sort_key_to_f64(cov_vals[0].0);
            }
            let mut prev_v = T::sort_key_to_f64(cov_vals[0].0);
            for (idx, &(k, w)) in cov_vals.iter().enumerate() {
                let v = T::sort_key_to_f64(k);
                let mid = cum + 0.5 * w;
                if idx == 0 {
                    if target <= mid {
                        return v;
                    }
                } else if target <= mid {
                    let span = (mid - prev_mid).max(1e-30);
                    let frac = ((target - prev_mid) / span).clamp(0.0, 1.0);
                    return prev_v + frac * (v - prev_v);
                }
                cum += w;
                prev_mid = mid;
                prev_v = v;
            }
            prev_v
        } else {
            let mut first = true;
            let mut prev_v = 0.0_f64;
            for &(k, w, _) in &weighted_vals {
                if w <= 0.0 {
                    continue;
                }
                let v = T::sort_key_to_f64(k);
                let mid = cum + 0.5 * w;
                if first {
                    if target <= mid {
                        return v;
                    }
                    first = false;
                } else if target <= mid {
                    let span = (mid - prev_mid).max(1e-30);
                    let frac = ((target - prev_mid) / span).clamp(0.0, 1.0);
                    return prev_v + frac * (v - prev_v);
                }
                cum += w;
                prev_mid = mid;
                prev_v = v;
            }
            prev_v
        }
    };

    let median = weighted_quantile(50.0);

    // Unique count, majority, minority over pixels in the pixel set (weighted by coverage `c`).
    let set_thresh = if use_set_eps { PIXEL_SET_EPS } else { COV_EPS };
    let mut unique_count = 0usize;
    let mut maj_val = min_v;
    let mut maj_w = -1.0_f64;
    let mut min_val_freq = min_v;
    let mut min_w = f64::INFINITY;
    if all_unit {
        let mut idx = 0;
        while idx < unit_keys.len() {
            let k = unit_keys[idx];
            let start = idx;
            idx += 1;
            while idx < unit_keys.len() && unit_keys[idx] == k {
                idx += 1;
            }
            let gc = (idx - start) as f64;
            let v = T::sort_key_to_f64(k);
            unique_count += 1;
            if gc > maj_w {
                maj_w = gc;
                maj_val = v;
            }
            if gc < min_w {
                min_w = gc;
                min_val_freq = v;
            }
        }
    } else if w_eq_c {
        let mut idx = 0;
        while idx < cov_vals.len() {
            let k = cov_vals[idx].0;
            let mut gc = 0.0_f64;
            let mut any_in_set = false;
            while idx < cov_vals.len() && cov_vals[idx].0 == k {
                let c = cov_vals[idx].1;
                if c > set_thresh {
                    gc += c;
                    any_in_set = true;
                }
                idx += 1;
            }
            if !any_in_set {
                continue;
            }
            let v = T::sort_key_to_f64(k);
            unique_count += 1;
            if gc > maj_w {
                maj_w = gc;
                maj_val = v;
            }
            if gc < min_w {
                min_w = gc;
                min_val_freq = v;
            }
        }
    } else {
        let mut idx = 0;
        while idx < weighted_vals.len() {
            let k = weighted_vals[idx].0;
            let mut gc = 0.0_f64;
            let mut any_in_set = false;
            while idx < weighted_vals.len() && weighted_vals[idx].0 == k {
                let c = weighted_vals[idx].2;
                if c > set_thresh {
                    gc += c;
                    any_in_set = true;
                }
                idx += 1;
            }
            if !any_in_set {
                continue;
            }
            let v = T::sort_key_to_f64(k);
            unique_count += 1;
            if gc > maj_w {
                maj_w = gc;
                maj_val = v;
            }
            if gc < min_w {
                min_w = gc;
                min_val_freq = v;
            }
        }
    }

    let count_out = snap_near_int(count_cov);
    let (histogram, categories, category_areas) = if is_categorical {
        // T2 + T4: categorical histogram and `categories` always report exact coverage counts
        // summing to `count` (preserving float keys on float rasters), and `category_areas`
        // reports per-class ground area in m² (summing to `area`) for polygons.
        let mut cat_counts: Vec<f64> = Vec::new();
        let mut cat_vals: Vec<f64> = Vec::new();
        let mut cats_obj = serde_json::Map::new();
        let mut cat_areas_obj = serde_json::Map::new();
        if let Some(ref cats) = opts.categories
            && !cats.is_empty()
        {
            for &c_val in cats {
                let key = OrderedF64::new(c_val);
                let (cov_c, area_c) = cat_map.get(&key).copied().unwrap_or((0.0, 0.0));
                let cc = snap_near_int(cov_c);
                let kstr = format_category_key(key.0);
                cat_counts.push(cc);
                cat_vals.push(key.0);
                cats_obj.insert(kstr.clone(), serde_json::json!(cc));
                if geom_kind == ZonalGeomKind::Polygon {
                    cat_areas_obj.insert(kstr, serde_json::json!(area_c));
                }
            }
        } else {
            for (key, (cov_c, area_c)) in cat_map {
                let cc = snap_near_int(cov_c);
                let kstr = format_category_key(key.0);
                cat_counts.push(cc);
                cat_vals.push(key.0);
                cats_obj.insert(kstr.clone(), serde_json::json!(cc));
                if geom_kind == ZonalGeomKind::Polygon {
                    cat_areas_obj.insert(kstr, serde_json::json!(area_c));
                }
            }
        }
        (
            BandHistogram::Categorical(serde_json::json!([cat_counts, cat_vals])),
            Some(cats_obj),
            (geom_kind == ZonalGeomKind::Polygon).then_some(cat_areas_obj),
        )
    } else {
        // T4: numeric histogram always reports coverage counts summing to `count`, in numpy's
        // bins (the values are sorted, so each bin is a run of them).
        let dtype = opts.hist_dtype.unwrap_or_else(|| {
            if all_unit {
                HistDtype::infer(unit_keys.iter().map(|&k| T::sort_key_to_f64(k) as f32))
            } else if w_eq_c {
                HistDtype::infer(cov_vals.iter().map(|&(k, _)| T::sort_key_to_f64(k) as f32))
            } else {
                HistDtype::infer(weighted_vals.iter().map(|&(k, _, _)| T::sort_key_to_f64(k) as f32))
            }
        });
        let edges = opts.histogram_bin_edges(Some((min_v, max_v)), dtype);
        let value = |k: T::SortKey| T::sort_key_to_f64(k);
        let hist_w: Vec<f64> = if all_unit {
            sorted_bin_ranges(&unit_keys, &edges, |&k| value(k))
                .into_iter()
                .map(|r| r.len() as f64)
                .collect()
        } else if w_eq_c {
            sorted_bin_ranges(&cov_vals, &edges, |&(k, _)| value(k))
                .into_iter()
                .map(|r| cov_vals[r].iter().fold(0.0, |acc, &(_, c)| acc + c))
                .collect()
        } else {
            sorted_bin_ranges(&weighted_vals, &edges, |&(k, _, _)| value(k))
                .into_iter()
                .map(|r| weighted_vals[r].iter().fold(0.0, |acc, &(_, _, c)| acc + c))
                .collect()
        };
        (
            BandHistogram::NumericFloat(hist_w, edges),
            None,
            None,
        )
    };
    let (area, length) = match geom_kind {
        ZonalGeomKind::Polygon => (Some(Some(area_valid_m2)), None),
        ZonalGeomKind::Line => (Some(None), Some(length_valid_m)),
        ZonalGeomKind::Point => (Some(None), None),
    };
    let pcts: Vec<f64> = if opts.percentiles.is_empty() {
        vec![2.0, 98.0]
    } else {
        opts.percentiles.clone()
    };
    BandStats {
        min: Some(StatScalar::F64(min_v)),
        max: Some(StatScalar::F64(max_v)),
        mean: Some(mean),
        count: StatCount::Float(count_out),
        sum: sum_cov,
        std: Some(std),
        median: Some(StatScalar::F64(median)),
        majority: Some(StatScalar::F64(maj_val)),
        minority: Some(StatScalar::F64(min_val_freq)),
        unique: StatCount::Float(unique_count as f64),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels_out),
        valid_pixels: StatCount::Float(valid_pixels as f64),
        percentiles: pcts
            .into_iter()
            .map(|p| (p, Some(StatScalar::F64(weighted_quantile(p)))))
            .collect(),
        histogram,
        categories,
        category_areas,
        area,
        length,
        description: (!description.is_empty()).then(|| description.to_string()),
    }
    .to_json()
}

/// Shared CPU+GPU polygon-relative `(valid_percent, masked_pixels)` computation.
/// Snaps floating-point coverage sum drift (`<= 1e-6 * poly_area`) to `(100.0, 0.0)` when no
/// pixels were masked so CPU and GPU agree identically on fully-valid polygons.
pub fn weighted_valid_percent_and_masked(
    count_cov: f64,
    valid_pixels: usize,
    masked_pixels: usize,
    total_geom_area_px: Option<f64>,
) -> (f64, f64) {
    if let Some(poly_area) = total_geom_area_px
        && poly_area > COV_EPS
    {
        let diff = (poly_area - count_cov).max(0.0);
        if masked_pixels == 0 && diff <= 1e-6 * poly_area.max(1.0) {
            (100.0, 0.0)
        } else {
            (((count_cov / poly_area) * 100.0).clamp(0.0, 100.0), diff)
        }
    } else {
        let total_touched = valid_pixels + masked_pixels;
        let vp = if total_touched > 0 {
            ((valid_pixels as f64 / total_touched as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        (vp, masked_pixels as f64)
    }
}

/// Lightweight single-pass `f64` streaming zonal statistics accumulator (#797).
///
/// Computes exact weighted `min`, `max`, `mean`, `std`, `sum`, `count`, `area`, `valid_pixels`,
/// `masked_pixels`, and `valid_percent` over pre-computed `(cov, area_model)` weights for one
/// timestep without per-slice heap allocations or geometry re-rasterization.
#[derive(Debug, Clone)]
pub struct StreamingZonalAcc {
    valid_pixels: usize,
    masked_pixels: usize,
    valid_pixels_all: usize,
    masked_pixels_all: usize,
    count_cov: f64,
    sum_cov: f64,
    area_valid_m2: f64,
    length_valid_m: f64,
    w_total: f64,
    w_mean: f64,
    w_m2: f64,
    min_v: f64,
    max_v: f64,
    min_v_all: f64,
    max_v_all: f64,
}

impl Default for StreamingZonalAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingZonalAcc {
    pub fn new() -> Self {
        Self {
            valid_pixels: 0,
            masked_pixels: 0,
            valid_pixels_all: 0,
            masked_pixels_all: 0,
            count_cov: 0.0,
            sum_cov: 0.0,
            area_valid_m2: 0.0,
            length_valid_m: 0.0,
            w_total: 0.0,
            w_mean: 0.0,
            w_m2: 0.0,
            min_v: f64::INFINITY,
            max_v: f64::NEG_INFINITY,
            min_v_all: f64::INFINITY,
            max_v_all: f64::NEG_INFINITY,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.valid_pixels = 0;
        self.masked_pixels = 0;
        self.valid_pixels_all = 0;
        self.masked_pixels_all = 0;
        self.count_cov = 0.0;
        self.sum_cov = 0.0;
        self.area_valid_m2 = 0.0;
        self.length_valid_m = 0.0;
        self.w_total = 0.0;
        self.w_mean = 0.0;
        self.w_m2 = 0.0;
        self.min_v = f64::INFINITY;
        self.max_v = f64::NEG_INFINITY;
        self.min_v_all = f64::INFINITY;
        self.max_v_all = f64::NEG_INFINITY;
    }

    #[inline(always)]
    pub fn push_masked(&mut self, all_count: usize, in_set_count: usize) {
        self.masked_pixels_all += all_count;
        self.masked_pixels += in_set_count;
    }

    #[inline(always)]
    pub fn push(
        &mut self,
        v: f64,
        cov: f64,
        weight: f64,
        area_m2: f64,
        in_pixel_set: bool,
    ) {
        self.push_with_length(v, cov, weight, area_m2, 0.0, in_pixel_set);
    }

    #[inline(always)]
    pub fn push_with_length(
        &mut self,
        v: f64,
        cov: f64,
        weight: f64,
        area_m2: f64,
        length_m: f64,
        in_pixel_set: bool,
    ) {
        if !v.is_finite() {
            self.masked_pixels_all += 1;
            if in_pixel_set {
                self.masked_pixels += 1;
            }
            return;
        }
        self.valid_pixels_all += 1;
        self.count_cov += cov;
        self.sum_cov += cov * v;
        self.area_valid_m2 += area_m2;
        self.length_valid_m += length_m;
        if v < self.min_v_all {
            self.min_v_all = v;
        }
        if v > self.max_v_all {
            self.max_v_all = v;
        }
        if in_pixel_set {
            self.valid_pixels += 1;
            if v < self.min_v {
                self.min_v = v;
            }
            if v > self.max_v {
                self.max_v = v;
            }
        }
        if weight > 0.0 {
            let new_w = self.w_total + weight;
            let delta = v - self.w_mean;
            self.w_mean += (weight / new_w) * delta;
            self.w_m2 += weight * delta * (v - self.w_mean);
            self.w_total = new_w;
        }
    }

    pub fn finalize_json(
        &self,
        geom_kind: ZonalGeomKind,
        total_geom_area_px: Option<f64>,
        description: &str,
    ) -> serde_json::Value {
        let mut valid_pixels = self.valid_pixels;
        let mut masked_pixels = self.masked_pixels;
        let mut min_v = self.min_v;
        let mut max_v = self.max_v;
        if valid_pixels == 0 {
            valid_pixels = self.valid_pixels_all;
            masked_pixels = self.masked_pixels_all;
            min_v = self.min_v_all;
            max_v = self.max_v_all;
        }
        let mut obj = serde_json::Map::new();
        if valid_pixels == 0 || self.w_total <= 0.0 {
            let masked_out = total_geom_area_px
                .filter(|&a| a > COV_EPS)
                .unwrap_or(masked_pixels as f64);
            obj.insert("min".into(), serde_json::Value::Null);
            obj.insert("max".into(), serde_json::Value::Null);
            obj.insert("mean".into(), serde_json::Value::Null);
            obj.insert("count".into(), serde_json::json!(0));
            obj.insert("sum".into(), serde_json::json!(0.0));
            obj.insert("std".into(), serde_json::Value::Null);
            obj.insert("valid_percent".into(), serde_json::json!(0.0));
            obj.insert("masked_pixels".into(), serde_json::json!(masked_out));
            obj.insert("valid_pixels".into(), serde_json::json!(0));
            match geom_kind {
                ZonalGeomKind::Polygon => {
                    obj.insert("area".into(), serde_json::json!(0.0));
                }
                ZonalGeomKind::Line => {
                    obj.insert("area".into(), serde_json::Value::Null);
                    obj.insert("length".into(), serde_json::json!(0.0));
                }
                ZonalGeomKind::Point => {
                    obj.insert("area".into(), serde_json::Value::Null);
                }
            }
        } else {
            let std = (self.w_m2 / self.w_total).max(0.0).sqrt();
            let (valid_percent, masked_pixels_out) = weighted_valid_percent_and_masked(
                self.count_cov,
                valid_pixels,
                masked_pixels,
                total_geom_area_px,
            );
            let count_out = snap_near_int(self.count_cov);
            obj.insert("min".into(), serde_json::json!(min_v));
            obj.insert("max".into(), serde_json::json!(max_v));
            obj.insert("mean".into(), serde_json::json!(self.w_mean));
            obj.insert("count".into(), serde_json::json!(count_out));
            obj.insert("sum".into(), serde_json::json!(self.sum_cov));
            obj.insert("std".into(), serde_json::json!(std));
            obj.insert("valid_percent".into(), serde_json::json!(valid_percent));
            obj.insert("masked_pixels".into(), serde_json::json!(masked_pixels_out));
            obj.insert("valid_pixels".into(), serde_json::json!(valid_pixels as f64));
            match geom_kind {
                ZonalGeomKind::Polygon => {
                    obj.insert("area".into(), serde_json::json!(self.area_valid_m2));
                }
                ZonalGeomKind::Line => {
                    obj.insert("area".into(), serde_json::Value::Null);
                    obj.insert("length".into(), serde_json::json!(self.length_valid_m));
                }
                ZonalGeomKind::Point => {
                    obj.insert("area".into(), serde_json::Value::Null);
                }
            }
        }
        if !description.is_empty() {
            obj.insert("description".into(), serde_json::json!(description));
        }
        serde_json::Value::Object(obj)
    }
}


/// Compute exact analytical coverage-weighted & ellipsoidal-area-weighted zonal statistics
/// over pre-rendered band planes on a Geographic (`EPSG:4326`) grid covering `wgs_bbox`.
///
/// Used for heterogeneous-grid or explicit-`width`/`height` mosaic and multi-asset expression
/// statistics so polygon statistics always retain fractional coverage weights, ellipsoidal
/// `area` / `category_areas`, and polygon-relative `valid_percent` / `masked_pixels`.
pub fn compute_exact_grid_polygon_stats(
    planes: &[(&str, &str, &[f32])],
    wgs_bbox: [f64; 4],
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_exact_grid_polygon_stats_in_crs(
        planes,
        wgs_bbox,
        &CrsModel::Geographic,
        win_w,
        win_h,
        pm,
        opts,
    )
}

/// [`compute_exact_grid_polygon_stats`] for `f64` band planes, preserving full precision for
/// wide integer (`int32`, `uint32`, `int64`, `uint64`) and `float64` rasters.
pub fn compute_exact_grid_polygon_stats_f64(
    planes: &[(&str, &str, &[f64])],
    wgs_bbox: [f64; 4],
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_exact_grid_polygon_stats_in_crs_f64(
        planes,
        wgs_bbox,
        &CrsModel::Geographic,
        win_w,
        win_h,
        pm,
        opts,
    )
}

struct ExactGridSpec<'a> {
    bbox: [f64; 4],
    crs: &'a CrsModel,
    win_w: usize,
    win_h: usize,
}

/// [`compute_exact_grid_polygon_stats`] in an arbitrary evaluation CRS (`grid_crs` and `grid_bbox`),
/// preserving metric pixels for cross-UTM / shifted-origin STAC statistics without degree distortion.
pub fn compute_exact_grid_polygon_stats_in_crs(
    planes: &[(&str, &str, &[f32])],
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> serde_json::Value {
    exact_grid_polygon_stats_in_crs_with(
        planes,
        ExactGridSpec {
            bbox: grid_bbox,
            crs: grid_crs,
            win_w,
            win_h,
        },
        pm,
        opts,
        compute_typed_weighted_band_stats,
    )
}

/// `f64` twin of [`compute_exact_grid_polygon_stats_in_crs`].
pub fn compute_exact_grid_polygon_stats_in_crs_f64(
    planes: &[(&str, &str, &[f64])],
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> serde_json::Value {
    exact_grid_polygon_stats_in_crs_with(
        planes,
        ExactGridSpec {
            bbox: grid_bbox,
            crs: grid_crs,
            win_w,
            win_h,
        },
        pm,
        opts,
        compute_typed_weighted_f64_band_stats,
    )
}

fn exact_grid_polygon_stats_in_crs_with<T>(
    planes: &[(&str, &str, &[T])],
    grid: ExactGridSpec<'_>,
    pm: &PolygonMask,
    opts: &StatsOptions,
    eval_plane: impl Fn(&[T], &TypedWeightedStatsParams<'_>) -> serde_json::Value,
) -> serde_json::Value {
    let ExactGridSpec {
        bbox: grid_bbox,
        crs: grid_crs,
        win_w,
        win_h,
    } = grid;
    let geom_kind = if !pm.polygons.is_empty() {
        ZonalGeomKind::Polygon
    } else if !pm.lines.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    };
    let [w, s, e, n] = grid_bbox;
    let dx = (e - w) / win_w.max(1) as f64;
    let dy = (n - s) / win_h.max(1) as f64;
    let p2c = cogzilla_raster::Affine2D {
        a: dx,
        b: 0.0,
        c: w,
        d: 0.0,
        e: -dy,
        f: n,
    };
    let Some(c2p) = p2c.invert() else {
        let mut out = serde_json::Map::new();
        for &(key, desc, _) in planes {
            out.insert(key.to_string(), compute_f32_band_stats(&[], desc, opts));
        }
        return serde_json::Value::Object(out);
    };
    let is_geo = matches!(grid_crs, CrsModel::Geographic);
    let total_verts = pm.vertex_count();
    let grid_shifts = |ring: &[(f64, f64)]| -> Vec<f64> {
        if !is_geo {
            return vec![0.0];
        }
        ring_lon_shifts(ring, (w - 1e-9, e + 1e-9))
    };

    let mut polys_px: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(pm.polygons.len());
    let mut total_poly_area_px_val = 0.0_f64;
    let mut planar = PlanarParts::new(pm.polygons.len(), lon_period_px(&p2c, is_geo));
    let project = |poly: &Vec<Vec<(f64, f64)>>, shift: f64| -> Vec<Vec<(f64, f64)>> {
        poly.iter()
            .map(|ring| {
                densify_ring_lonlat_to_pixel(
                    ring,
                    &RingToPixelOpts {
                        crs: grid_crs,
                        crs_to_pixel: &c2p,
                        gcp_poly: None,
                        is_geo_dataset: true,
                        densify_lonlat: false,
                        lon_shift_deg: shift,
                        total_vertices_hint: total_verts,
                    },
                )
            })
            .collect()
    };
    for poly in &pm.polygons {
        let shifts = poly
            .first()
            .map(|outer| grid_shifts(outer))
            .unwrap_or_else(|| vec![0.0]);
        let copies: Vec<_> = shifts.iter().map(|&shift| project(poly, shift)).collect();
        if let Some(first) = copies.first() {
            total_poly_area_px_val += polygon_total_area_px(std::slice::from_ref(first));
        }
        planar.add(&shifts, &copies, |shift| project(poly, shift));
        polys_px.extend(copies);
    }
    let mut lines_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(pm.lines.len());
    for line in &pm.lines {
        for shift in grid_shifts(line) {
            lines_px.push(densify_ring_lonlat_to_pixel(
                line,
                &RingToPixelOpts {
                    crs: grid_crs,
                    crs_to_pixel: &c2p,
                    gcp_poly: None,
                    is_geo_dataset: true,
                    densify_lonlat: false,
                    lon_shift_deg: shift,
                    total_vertices_hint: total_verts,
                },
            ));
        }
    }
    let mut pts_px: Vec<(f64, f64)> = Vec::with_capacity(pm.points.len());
    for &(lo, la) in &pm.points {
        if is_geo {
            let adj_lo = if lo < w && lo + 360.0 <= e {
                lo + 360.0
            } else if lo > e && lo - 360.0 >= w {
                lo - 360.0
            } else {
                lo
            };
            pts_px.push(c2p.forward(adj_lo, la));
        } else {
            let (cx, cy) = grid_crs.from_lonlat_deg(lo, la);
            pts_px.push(c2p.forward(cx, cy));
        }
    }

    let cov = rasterize_exact_coverage(&polys_px, &lines_px, &pts_px, 0, 0, win_w, win_h);
    let geom = match geom_kind {
        ZonalGeomKind::Polygon => {
            let area_model = PixelAreaModel::build(grid_crs, &p2c, 0, 0, win_w, win_h);
            let polygons_only =
                lines_px.is_empty() && pts_px.is_empty() && planar.coverage_matches();
            let total_area_px = Some(polygon_union_area_px(
                &planar.polys_px,
                total_poly_area_px_val,
                planar.lon_period_px,
                polygons_only.then_some(&cov[..]),
                0,
                0,
                win_w,
                win_h,
            ));
            PreparedZonalGeom::Polygon {
                area_model,
                total_area_px,
            }
        }
        ZonalGeomKind::Line => {
            let Ok(line_len_m) = rasterize_line_geodesic_lengths_m(
                &lines_px,
                grid_crs,
                &p2c,
                0,
                0,
                win_w,
                win_h,
            ) else {
                let mut out = serde_json::Map::new();
                for &(key, desc, _) in planes {
                    out.insert(key.to_string(), compute_f32_band_stats(&[], desc, opts));
                }
                return serde_json::Value::Object(out);
            };
            PreparedZonalGeom::Line { line_len_m }
        }
        ZonalGeomKind::Point => PreparedZonalGeom::Point,
    };

    let mut out = serde_json::Map::new();
    for &(key, desc, plane) in planes {
        out.insert(
            key.to_string(),
            eval_plane(
                plane,
                &TypedWeightedStatsParams {
                    cov: &cov,
                    win_w,
                    win_h,
                    geom: geom.as_weighted_geom(),
                    area_weighted: opts.area_weighted,
                    description: desc,
                    opts,
                },
            ),
        );
    }
    serde_json::Value::Object(out)
}


#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::Affine2D;
    use crate::coverage::{ring_area_px, wgs84_geographic_cell_area_m2};

    #[test]
    fn overlapping_geometry_collection_is_fully_valid_over_valid_data() {
        // 10x10 one-degree grid of valid data; two 5x5 squares sharing a 2x2 corner (union 46).
        let data = vec![1.0f32; 100];
        let gc = serde_json::json!({"type": "GeometryCollection", "geometries": [
            {"type": "Polygon", "coordinates": [[[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0], [1.0, 1.0]]]},
            {"type": "Polygon", "coordinates": [[[4.0, 4.0], [9.0, 4.0], [9.0, 9.0], [4.0, 9.0], [4.0, 4.0]]]}
        ]});
        let (pm, _) = crate::PolygonMask::from_geojson(&gc).unwrap();
        let out = compute_exact_grid_polygon_stats(
            &[("b1", "b1", &data)],
            [0.0, 0.0, 10.0, 10.0],
            10,
            10,
            &pm,
            &StatsOptions::default(),
        );
        let b1 = &out["b1"];
        assert!((b1["count"].as_f64().unwrap() - 46.0).abs() < 1e-6, "{b1}");
        assert_eq!(b1["valid_percent"].as_f64(), Some(100.0), "{b1}");
        assert_eq!(b1["masked_pixels"].as_f64(), Some(0.0), "{b1}");
    }

    fn sum_cov(cov: &[f64]) -> f64 {
        cov.iter().sum()
    }

    #[test]
    fn exact_coverage_matches_analytic_area_to_1e_6_on_all_shapes() {
        // 1. 3x3 grid-aligned (true = 9.0)
        let poly = vec![vec![vec![(2.0, 2.0), (5.0, 2.0), (5.0, 5.0), (2.0, 5.0), (2.0, 2.0)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
        assert!((sum_cov(&cov) - 9.0).abs() < 1e-12);

        // 2. 3x3 shifted half a pixel (true = 9.0)
        let poly = vec![vec![vec![(2.5, 2.5), (5.5, 2.5), (5.5, 5.5), (2.5, 5.5), (2.5, 2.5)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
        assert!((sum_cov(&cov) - 9.0).abs() < 1e-12);

        // 3. 3x3 grown 0.1 px per side -> 3.2 x 3.2 (true = 10.24)
        let poly = vec![vec![vec![(1.9, 1.9), (5.1, 1.9), (5.1, 5.1), (1.9, 5.1), (1.9, 1.9)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
        assert!((sum_cov(&cov) - 10.24).abs() < 1e-12);

        // 4. Sliver 0.2 px wide by 100 long (true = 20.0)
        let poly = vec![vec![vec![(5.3, 1.0), (5.5, 1.0), (5.5, 101.0), (5.3, 101.0), (5.3, 1.0)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 105);
        assert!((sum_cov(&cov) - 20.0).abs() < 1e-12);

        // 5. Right triangle 100x100 (true = 5000.0)
        let poly = vec![vec![vec![(1.3, 2.7), (101.3, 2.7), (101.3, 102.7), (1.3, 2.7)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 110, 110);
        assert!((sum_cov(&cov) - 5000.0).abs() < 1e-9);

        // 6. 50x50 square (true = 2500.0)
        let poly = vec![vec![vec![(3.7, 4.2), (53.7, 4.2), (53.7, 54.2), (3.7, 54.2), (3.7, 4.2)]]];
        let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 60, 60);
        assert!((sum_cov(&cov) - 2500.0).abs() < 1e-10);
    }

    #[test]
    fn adjacent_polygons_holes_multipolygon_and_subpixel() {
        // Adjacent polygons split along a diagonal line inside cells -> sum equals union with no double count
        let left = vec![vec![vec![(1.2, 1.3), (4.7, 1.3), (4.7, 6.8), (1.2, 1.3)]]];
        let right = vec![vec![vec![(1.2, 1.3), (4.7, 6.8), (1.2, 6.8), (1.2, 1.3)]]];
        let union = vec![vec![vec![(1.2, 1.3), (4.7, 1.3), (4.7, 6.8), (1.2, 6.8), (1.2, 1.3)]]];
        let cl = rasterize_exact_coverage(&left, &[], &[], 0, 0, 10, 10);
        let cr = rasterize_exact_coverage(&right, &[], &[], 0, 0, 10, 10);
        let cu = rasterize_exact_coverage(&union, &[], &[], 0, 0, 10, 10);
        for i in 0..cu.len() {
            assert!((cl[i] + cr[i] - cu[i]).abs() < 1e-12, "cell {i} double-count mismatch");
        }

        // Polygon with hole: 6x6 outer (36) minus 2x2 hole (4) = 32.0
        let with_hole = vec![vec![
            vec![(1.0, 1.0), (7.0, 1.0), (7.0, 7.0), (1.0, 7.0), (1.0, 1.0)],
            vec![(3.0, 3.0), (5.0, 3.0), (5.0, 5.0), (3.0, 5.0), (3.0, 3.0)],
        ]];
        let ch = rasterize_exact_coverage(&with_hole, &[], &[], 0, 0, 10, 10);
        assert!((sum_cov(&ch) - 32.0).abs() < 1e-12);

        // MultiPolygon: two disjoint 2x2 squares = 8.0
        let mp = vec![
            vec![vec![(0.5, 0.5), (2.5, 0.5), (2.5, 2.5), (0.5, 2.5), (0.5, 0.5)]],
            vec![vec![(5.2, 5.2), (7.2, 5.2), (7.2, 7.2), (5.2, 7.2), (5.2, 5.2)]],
        ];
        let cm = rasterize_exact_coverage(&mp, &[], &[], 0, 0, 10, 10);
        assert!((sum_cov(&cm) - 8.0).abs() < 1e-12);

        // Sub-pixel polygon (0.2 x 0.3 = 0.06) inside pixel (4, 4) returns fractional weight & pixel value
        let tiny = vec![vec![vec![(4.2, 4.3), (4.4, 4.3), (4.4, 4.6), (4.2, 4.6), (4.2, 4.3)]]];
        let ct = rasterize_exact_coverage(&tiny, &[], &[], 4, 4, 1, 1);
        assert!((ct[0] - 0.06).abs() < 1e-12);
        let st = compute_typed_weighted_band_stats(
            &[42.5_f32],
            &TypedWeightedStatsParams {
                cov: &ct,
                win_w: 1,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &StatsOptions::default(),
            },
        );
        assert!((st["count"].as_f64().unwrap() - 0.06).abs() < 1e-12);
        assert!((st["mean"].as_f64().unwrap() - 42.5).abs() < 1e-6);
        assert!((st["area"].as_f64().unwrap() - 54.0).abs() < 1e-9);
    }

    #[test]
    fn ellipsoidal_area_and_40n_60n_cos_weighted_mean() {
        // 1. 1° x 1° box at equator (0..1N) and at 60N (59.5..60.5N) on WGS84
        // Exact reference values verified against pyproj.Geod(ellps="WGS84"):
        // 0..1N = 12308.463926 km^2, 59.5..60.5N = 6216.722658 km^2
        let eq_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 0.0, 1.0) / 1e6;
        let hi_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 59.5, 60.5) / 1e6;
        assert!(
            (eq_km2 - 12_308.463_9).abs() < 1e-3,
            "equator 1x1 deg area expected 12308.4639 km2, got {eq_km2}"
        );
        assert!(
            (hi_km2 - 6_216.722_7).abs() < 1e-3,
            "60N 1x1 deg area expected 6216.7227 km2, got {hi_km2}"
        );

        // 2. Synthetic EPSG:4326 raster over 40N..60N (0.05° resolution -> 400 rows x 20 cols)
        // whose pixel value equals its center latitude.
        let win_w = 20usize;
        let win_h = 400usize;
        let step = 20.0 / win_h as f64;
        let p2c = Affine2D {
            a: step,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -step,
            f: 60.0,
        };
        let mut pixels = vec![0.0_f32; win_w * win_h];
        for r in 0..win_h {
            let lat_center = 60.0 - (r as f64 + 0.5) * step;
            for c in 0..win_w {
                pixels[r * win_w + c] = lat_center as f32;
            }
        }
        let cov = vec![1.0_f64; win_w * win_h];
        let area_model = PixelAreaModel::build(&CrsModel::Geographic, &p2c, 0, 0, win_w, win_h);
        let default_opts = StatsOptions::default();
        let st_weighted = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov,
                win_w,
                win_h,
                geom: WeightedGeom::Polygon {
                    area_model: &area_model,
                    total_area_px: None,
                },
                area_weighted: true,
                description: "lat",
                opts: &default_opts,
            },
        );
        let st_unweighted = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov,
                win_w,
                win_h,
                geom: WeightedGeom::Polygon {
                    area_model: &area_model,
                    total_area_px: None,
                },
                area_weighted: false,
                description: "lat",
                opts: &default_opts,
            },
        );

        // Exact analytic WGS84 ellipsoidal mean latitude over 40..60N:
        // Compare against exact sum(lat_center * band_area) / sum(band_area) (~49.306° vs 50.0° unweighted)
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for r in 0..win_h {
            let lat_top = 60.0 - r as f64 * step;
            let lat_bot = lat_top - step;
            let a = wgs84_geographic_cell_area_m2(0.0, step, lat_bot, lat_top);
            num += (0.5 * (lat_top + lat_bot)) * a;
            den += a;
        }
        let expected_weighted = num / den;
        let got_weighted = st_weighted["mean"].as_f64().unwrap();
        let got_unweighted = st_unweighted["mean"].as_f64().unwrap();
        assert!(
            ((got_weighted - expected_weighted) / expected_weighted).abs() < 1e-6,
            "weighted mean {got_weighted} vs analytic {expected_weighted}"
        );
        assert!(
            (got_unweighted - 50.0).abs() < 1e-5,
            "unweighted mean expected 50.0, got {got_unweighted}"
        );
        assert!(
            (got_weighted - 49.306).abs() < 0.02,
            "40N..60N ellipsoidal mean should be ~49.306°, got {got_weighted}"
        );

        // 3. Small UTM polygon: PixelAreaModel short-circuits to Constant so area_weighted true == false
        let utm = CrsModel::from_epsg(32610).unwrap();
        let p2c_utm = Affine2D {
            a: 30.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -30.0,
            f: 4_200_000.0,
        };
        let utm_model = PixelAreaModel::build(&utm, &p2c_utm, 0, 0, 10, 10);
        assert!(utm_model.is_constant(), "small UTM window must short-circuit to Constant");
    }

    #[test]
    fn q1_q2_q3_zero_cov_categorical_and_point_line_semantics() {
        // Q1: Grid-aligned 3x3 square surrounded by extreme outlier neighbors (-999, +999)
        // with floating-point edge-touch perturbation (1e-15).
        // valid_pixels must be 9 (not 15) and min/max must reflect only the 9 interior pixels.
        let win = 5usize;
        let mut pixels = vec![999.0f32; win * win];
        pixels[0] = -999.0;
        for r in 1..4 {
            for c in 1..4 {
                pixels[r * win + c] = (r * 10 + c) as f32; // 11..33
            }
        }
        let ring = vec![
            (1.0 - 1e-15, 1.0 - 1e-15),
            (4.0 + 1e-15, 1.0 - 1e-15),
            (4.0 + 1e-15, 4.0 + 1e-15),
            (1.0 - 1e-15, 4.0 + 1e-15),
            (1.0 - 1e-15, 1.0 - 1e-15),
        ];
        let cov = rasterize_exact_coverage(&[vec![ring]], &[], &[], 0, 0, win, win);
        let opts = StatsOptions::default();
        let st = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov,
                win_w: win,
                win_h: win,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert_eq!(st["valid_pixels"].as_f64().unwrap(), 9.0);
        assert_eq!(st["count"].as_f64().unwrap(), 9.0);
        assert_eq!(st["min"].as_f64().unwrap(), 11.0);
        assert_eq!(st["max"].as_f64().unwrap(), 33.0);

        // Q2: categorical=true returns [[counts], [values]] histogram + categories map
        let cat_px = vec![1.0f32; 1600];
        let cat_cov = vec![1.0f64; 1600];
        let cat_opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let st_cat = compute_typed_weighted_band_stats(
            &cat_px,
            &TypedWeightedStatsParams {
                cov: &cat_cov,
                win_w: 40,
                win_h: 40,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &cat_opts,
            },
        );
        assert_eq!(st_cat["histogram"], serde_json::json!([[1600.0], [1.0]]));
        assert_eq!(st_cat["categories"]["1"], serde_json::json!(1600.0));

        let cat_opts2 = StatsOptions {
            categorical: true,
            categories: Some(vec![1.0, 2.0]),
            ..Default::default()
        };
        let st_cat2 = compute_typed_weighted_band_stats(
            &cat_px,
            &TypedWeightedStatsParams {
                cov: &cat_cov,
                win_w: 40,
                win_h: 40,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &cat_opts2,
            },
        );
        assert_eq!(st_cat2["histogram"], serde_json::json!([[1600.0, 0.0], [1.0, 2.0]]));

        // Q3: Point -> count=1, area=null; 100-px diagonal LineString -> count=141.421..., area=null, length in m
        let utm = CrsModel::from_epsg(32610).unwrap();
        let p2c = Affine2D {
            a: 30.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -30.0,
            f: 4_200_000.0,
        };
        let pt_cov = rasterize_exact_coverage(&[], &[], &[(2.5, 2.5)], 0, 0, 5, 5);
        let st_pt = compute_typed_weighted_band_stats(
            &[42.0f32; 25],
            &TypedWeightedStatsParams {
                cov: &pt_cov,
                win_w: 5,
                win_h: 5,
                geom: WeightedGeom::Point,
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert_eq!(st_pt["count"].as_f64().unwrap(), 1.0);
        assert!(st_pt["area"].is_null(), "Point must have area=null, got {:?}", st_pt["area"]);

        let diag = vec![(0.0, 0.0), (100.0, 100.0)];
        let line_cov =
            rasterize_exact_coverage(&[], std::slice::from_ref(&diag), &[], 0, 0, 100, 100);
        let line_len_m =
            rasterize_line_geodesic_lengths_m(&[diag], &utm, &p2c, 0, 0, 100, 100).unwrap();
        let st_line = compute_typed_weighted_band_stats(
            &vec![5.0f32; 10_000],
            &TypedWeightedStatsParams {
                cov: &line_cov,
                win_w: 100,
                win_h: 100,
                geom: WeightedGeom::Line {
                    line_len_m: &line_len_m,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        let expected_px = 100.0 * std::f64::consts::SQRT_2;
        assert!(
            (st_line["count"].as_f64().unwrap() - expected_px).abs() < 1e-6,
            "100-px diagonal count expected {expected_px}, got {}",
            st_line["count"]
        );
        assert!(st_line["area"].is_null(), "LineString must have area=null");
        let len_m = st_line["length"].as_f64().unwrap();
        let expected_m = expected_px * 30.0;
        assert!(
            (len_m - expected_m).abs() / expected_m < 2e-3,
            "100-px 30m UTM diagonal geodesic length expected ~{expected_m} m, got {len_m} m"
        );
    }

    #[test]
    fn radix_sort_and_unit_fast_path_match_general_weighted_stats() {
        // Verify order-preserving f32 <-> u32 bijection across negative, -0.0, +0.0, subnormals, positive.
        let specials = [-1e20f32, -10.5, -1.0, -1e-40, -0.0, 0.0, 1e-40, 1.0, 10.5, 1e20];
        let mut keys: Vec<u32> = specials.iter().map(|&v| f32_to_sortable_u32(v)).collect();
        for w in keys.windows(2) {
            assert!(w[0] <= w[1], "sortable u32 order broken: {:?}", keys);
        }
        assert_eq!(f32_to_sortable_u32(-0.0), f32_to_sortable_u32(0.0));
        for (&orig, &k) in specials.iter().zip(&keys) {
            let rt = sortable_u32_to_f32(k);
            assert_eq!(rt, orig);
        }

        // Verify radix sort on 2500 elements (> 1024 threshold) for u32 and (u32, f64).
        let n = 2500usize;
        let pixels: Vec<f32> = (0..n)
            .map(|i| (((i * 7919 + 104729) % 2000) as f32 - 1000.0) * 0.013)
            .collect();
        let cov_unit = vec![1.0f64; n];
        let mut cov_frac = vec![1.0f64; n];
        cov_frac[0] = 0.25;
        cov_frac[n - 1] = 0.75;

        let opts = StatsOptions::default();
        // Unit-weight fast path (all c == 1.0, Constant area) vs general variable-area path
        // (same constant value per row via RowArea -> exercises Path 3).
        let st_unit = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov_unit,
                win_w: 50,
                win_h: 50,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        let st_general = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov_unit,
                win_w: 50,
                win_h: 50,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::PerRow(vec![900.0; 50]),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        for k in [
            "min",
            "max",
            "mean",
            "count",
            "sum",
            "std",
            "median",
            "majority",
            "minority",
            "unique",
            "percentile_2",
            "percentile_98",
            "area",
        ] {
            let a = st_unit[k].as_f64().unwrap();
            let b = st_general[k].as_f64().unwrap();
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "mismatch on {k}: {a} vs {b}");
        }
        assert_eq!(st_unit["histogram"], st_general["histogram"]);

        // Fractional-coverage Path 2 vs Path 3
        let st_cov = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov_frac,
                win_w: 50,
                win_h: 50,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(900.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        let st_cov_gen = compute_typed_weighted_band_stats(
            &pixels,
            &TypedWeightedStatsParams {
                cov: &cov_frac,
                win_w: 50,
                win_h: 50,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::PerRow(vec![900.0; 50]),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        for k in ["mean", "std", "median", "percentile_2", "percentile_98", "unique"] {
            let a = st_cov[k].as_f64().unwrap();
            let b = st_cov_gen[k].as_f64().unwrap();
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "cov mismatch on {k}: {a} vs {b}");
        }
        assert_eq!(st_cov["histogram"], st_cov_gen["histogram"]);

        // Verify histogram upper edge pinning never drops max_v due to float rounding (Fix #5)
        let opts_h = StatsOptions {
            histogram_bins: 3,
            histogram_range: Some((0.3, 1.0)),
            ..StatsOptions::default()
        };
        let st_h1 = compute_typed_weighted_band_stats(
            &[0.3f32, 0.5, 1.0, 1.0],
            &TypedWeightedStatsParams {
                cov: &[1.0; 4],
                win_w: 4,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(1.0),
                    total_area_px: None,
                },
                area_weighted: false,
                description: "b1",
                opts: &opts_h,
            },
        );
        let h1_sum: f64 = st_h1["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert_eq!(h1_sum, 4.0, "max_v=1.0 dropped from histogram: {:?}", st_h1["histogram"]);

        let st_h2 = compute_typed_weighted_band_stats(
            &[-4.440528e-8_f32, 27.136889_f32],
            &TypedWeightedStatsParams {
                cov: &[1.0; 2],
                win_w: 2,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(1.0),
                    total_area_px: None,
                },
                area_weighted: false,
                description: "b1",
                opts: &opts,
            },
        );
        let h2_sum: f64 = st_h2["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert_eq!(h2_sum, 2.0, "max_v dropped on default 10 bins: {:?}", st_h2["histogram"]);

        keys.clear();
    }

    #[test]
    fn exact_coverage_ignores_non_finite_projected_ring_vertices_without_scanline_bleed() {
        // A 4x4 square [2..6, 2..6] with an injected (NaN, NaN) vertex (simulating a pole/out-of-domain vertex)
        let poly = vec![vec![
            (2.0, 2.0),
            (f64::NAN, f64::NAN),
            (6.0, 2.0),
            (6.0, 6.0),
            (2.0, 6.0),
        ]];
        assert!((ring_area_px(&poly[0]) - 16.0).abs() < 1e-12);
        let cov = rasterize_exact_coverage(&[poly], &[], &[], 0, 0, 10, 10);
        let sum: f64 = cov.iter().sum();
        assert!((sum - 16.0).abs() < 1e-9, "expected exact 16.0 coverage without bleed, got {sum}");
        // Pixels to the right of col 6 must remain 0.0 (no unmatched run_delta bleed)
        assert_eq!(cov[3 * 10 + 8], 0.0);
    }

    #[test]
    fn multipoint_on_window_edges_is_not_dropped() {
        // MultiPoint whose extrema sit directly on the window corners (0, 10), (5, 5), (10, 0),
        // plus one strictly outside point (10.5, 5.0) that must still be excluded.
        let pts = [(0.0, 10.0), (5.0, 5.0), (10.0, 0.0), (10.5, 5.0)];
        let cov = rasterize_exact_coverage(&[], &[], &pts, 0, 0, 10, 10);
        assert_eq!(cov.iter().sum::<f64>(), 3.0);
        assert_eq!(cov[9 * 10], 1.0); // (0, 10) -> bottom-left cell (0, 9)
        assert_eq!(cov[5 * 10 + 5], 1.0); // (5, 5) -> center cell (5, 5)
        assert_eq!(cov[9], 1.0); // (10, 0) -> top-right cell (9, 0)
    }

    #[test]
    fn weighted_reducers_all_nan_zero_weight_single_pixel_and_f64_precision() {
        let opts = StatsOptions {
            percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            ..Default::default()
        };

        // 1. All-NaN pixels across Polygon, Line, and Point geometry kinds.
        let nan_px = [f32::NAN; 4];
        let full_cov = [1.0; 4];
        let poly_nan = compute_typed_weighted_band_stats(
            &nan_px,
            &TypedWeightedStatsParams {
                cov: &full_cov,
                win_w: 2,
                win_h: 2,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(100.0),
                    total_area_px: Some(4.0),
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert!(poly_nan["min"].is_null());
        assert!(poly_nan["mean"].is_null());
        assert_eq!(poly_nan["valid_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(poly_nan["masked_pixels"].as_f64().unwrap(), 4.0);
        assert_eq!(poly_nan["area"].as_f64().unwrap(), 0.0);

        let line_nan = compute_typed_weighted_band_stats(
            &nan_px,
            &TypedWeightedStatsParams {
                cov: &full_cov,
                win_w: 2,
                win_h: 2,
                geom: WeightedGeom::Line {
                    line_len_m: &[10.0; 4],
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert!(line_nan["area"].is_null());
        assert_eq!(line_nan["length"].as_f64().unwrap(), 0.0);

        // 2. All-zero coverage weights -> empty stats even with finite pixels.
        let zero_cov = compute_typed_weighted_band_stats(
            &[10.0f32, 20.0, 30.0, 40.0],
            &TypedWeightedStatsParams {
                cov: &[0.0; 4],
                win_w: 2,
                win_h: 2,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(100.0),
                    total_area_px: None,
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert!(zero_cov["min"].is_null());
        assert_eq!(zero_cov["count"].as_f64().unwrap(), 0.0);
        assert_eq!(zero_cov["valid_pixels"].as_f64().unwrap(), 0.0);

        // 3. Single-pixel f64 raster with fractional coverage.
        let single_f64 = compute_typed_weighted_f64_band_stats(
            &[1_000_000_000_001.0f64],
            &TypedWeightedStatsParams {
                cov: &[0.25],
                win_w: 1,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(400.0),
                    total_area_px: Some(0.25),
                },
                area_weighted: true,
                description: "id64",
                opts: &opts,
            },
        );
        assert_eq!(single_f64["min"].as_f64().unwrap(), 1_000_000_000_001.0);
        assert_eq!(single_f64["mean"].as_f64().unwrap(), 1_000_000_000_001.0);
        assert_eq!(single_f64["std"].as_f64().unwrap(), 0.0);
        assert_eq!(single_f64["count"].as_f64().unwrap(), 0.25);
        assert_eq!(single_f64["area"].as_f64().unwrap(), 100.0);
        assert_eq!(single_f64["valid_percent"].as_f64().unwrap(), 100.0);

        // 4. f64 categorical stats with category_areas preserves >24-bit integer keys.
        let cat_opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let cat_f64 = compute_typed_weighted_f64_band_stats(
            &[1_000_000_000_001.0, 1_000_000_000_003.0],
            &TypedWeightedStatsParams {
                cov: &[0.5, 1.0],
                win_w: 2,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &PixelAreaModel::Constant(100.0),
                    total_area_px: Some(1.5),
                },
                area_weighted: true,
                description: "cat64",
                opts: &cat_opts,
            },
        );
        assert_eq!(cat_f64["categories"]["1000000000001"].as_f64().unwrap(), 0.5);
        assert_eq!(cat_f64["categories"]["1000000000003"].as_f64().unwrap(), 1.0);
        assert_eq!(cat_f64["category_areas"]["1000000000001"].as_f64().unwrap(), 50.0);
        assert_eq!(cat_f64["category_areas"]["1000000000003"].as_f64().unwrap(), 100.0);
        assert_eq!(cat_f64["majority"].as_f64().unwrap(), 1_000_000_000_003.0);
        assert_eq!(cat_f64["minority"].as_f64().unwrap(), 1_000_000_000_001.0);
    }

    #[test]
    fn streaming_zonal_acc_and_valid_percent_snapping_edge_cases() {
        // 1. Empty / all-NaN StreamingZonalAcc
        let mut acc = StreamingZonalAcc::default();
        acc.push(f64::NAN, 1.0, 1.0, 100.0, true);
        acc.push_masked(1, 1);
        let empty = acc.finalize_json(ZonalGeomKind::Polygon, Some(2.0), "t0");
        assert!(empty["min"].is_null());
        assert_eq!(empty["valid_pixels"], 0);
        assert_eq!(empty["masked_pixels"].as_f64().unwrap(), 2.0);
        assert_eq!(empty["area"].as_f64().unwrap(), 0.0);
        assert_eq!(empty["description"], "t0");

        let empty_pt = acc.finalize_json(ZonalGeomKind::Point, None, "");
        assert!(empty_pt["area"].is_null());
        assert!(empty_pt.get("description").is_none());

        // 2. reset() clears state; weighted mean & std match exact weighted formula.
        acc.reset();
        acc.push(10.0, 0.25, 0.25, 25.0, true);
        acc.push(30.0, 0.75, 0.75, 75.0, true);
        let res = acc.finalize_json(ZonalGeomKind::Polygon, Some(1.0), "t1");
        // mean = 0.25*10 + 0.75*30 = 25.0; var = 0.25*(15^2) + 0.75*(5^2) = 75.0; std = sqrt(75)
        assert!((res["mean"].as_f64().unwrap() - 25.0).abs() < 1e-12);
        assert!((res["std"].as_f64().unwrap() - 75.0f64.sqrt()).abs() < 1e-12);
        assert_eq!(res["min"].as_f64().unwrap(), 10.0);
        assert_eq!(res["max"].as_f64().unwrap(), 30.0);
        assert_eq!(res["area"].as_f64().unwrap(), 100.0);
        assert_eq!(res["valid_percent"].as_f64().unwrap(), 100.0);

        // 3. Sub-pixel fallback when all pixels have in_pixel_set = false.
        acc.reset();
        acc.push(7.0, 1e-8, 1e-8, 1e-6, false);
        let tiny = acc.finalize_json(ZonalGeomKind::Polygon, None, "tiny");
        assert_eq!(tiny["min"].as_f64().unwrap(), 7.0);
        assert_eq!(tiny["valid_pixels"].as_f64().unwrap(), 1.0);

        // 4. weighted_valid_percent_and_masked drift-snapping vs partial coverage vs None total_area.
        assert_eq!(
            weighted_valid_percent_and_masked(9.999_999, 10, 0, Some(10.0)),
            (100.0, 0.0)
        );
        let (vp, mp) = weighted_valid_percent_and_masked(5.0, 5, 5, Some(10.0));
        assert!((vp - 50.0).abs() < 1e-12 && (mp - 5.0).abs() < 1e-12);
        assert_eq!(weighted_valid_percent_and_masked(0.0, 0, 0, None), (0.0, 0.0));
        assert_eq!(weighted_valid_percent_and_masked(3.0, 3, 1, None), (75.0, 1.0));
    }

    #[test]
    fn nonfinite_line_cell_edge_propagates_error() {
        let line = vec![(0.0, 0.5), (2.0, 0.5)];
        let err = crate::coverage::rasterize_line_geodesic_lengths_m_with(
            &[line],
            0,
            0,
            2,
            1,
            |px, py| {
                if (px - 1.0).abs() < 1e-9 {
                    (f64::NAN, f64::NAN)
                } else {
                    (px * 0.01, py * 0.01)
                }
            },
        )
        .expect_err("non-finite cell-edge coordinate must propagate an error");
        assert!(
            matches!(err, crate::ZonalError::InvalidGeometry(_)),
            "expected InvalidGeometry, got {err:?}"
        );
    }

    #[test]
    fn line_plus_disjoint_point_geometry_collection_gives_point_zero_length_weight() {
        // 4x1 grid in EPSG:4326 ([0..4] x [0..1]).
        // Line crosses cells 0 and 1 (value = 10.0), disjoint Point sits in cell 3 (value = 9999.0).
        let gc = serde_json::json!({
            "type": "GeometryCollection",
            "geometries": [
                { "type": "LineString", "coordinates": [[0.0, 0.5], [2.0, 0.5]] },
                { "type": "Point", "coordinates": [3.5, 0.5] }
            ]
        });
        let (pm, _) = crate::PolygonMask::from_geojson(&gc).unwrap();
        let pixels = [10.0_f32, 10.0, 50.0, 9999.0];
        let opts = StatsOptions {
            area_weighted: true,
            percentiles: vec![0.0, 50.0, 100.0],
            ..Default::default()
        };
        let out = compute_exact_grid_polygon_stats(
            &[("b1", "b1", &pixels)],
            [0.0, 0.0, 4.0, 1.0],
            4,
            1,
            &pm,
            &opts,
        );
        let b1 = &out["b1"];
        assert!(
            (b1["mean"].as_f64().unwrap() - 10.0).abs() < 1e-9,
            "disjoint point must have 0.0 length weight, got mean={}",
            b1["mean"]
        );
        assert!(
            b1["std"].as_f64().unwrap().abs() < 1e-9,
            "disjoint point must not affect length-weighted std, got std={}",
            b1["std"]
        );
        assert!(
            (b1["median"].as_f64().unwrap() - 10.0).abs() < 1e-9,
            "disjoint point must not affect length-weighted median, got median={}",
            b1["median"]
        );
        assert!(
            (b1["percentile_100"].as_f64().unwrap() - 10.0).abs() < 1e-9,
            "disjoint point must not affect length-weighted p100, got p100={}",
            b1["percentile_100"]
        );
    }

    #[test]
    fn weighted_stats_params_backwards_compat_adapter() {
        let cov = [0.5_f64, 1.0];
        let area_model = PixelAreaModel::Constant(100.0);
        let opts = StatsOptions::default();
        let legacy = compute_weighted_band_stats_with_params(
            &[10.0_f32, 20.0],
            &WeightedStatsParams {
                cov: &cov,
                win_w: 2,
                win_h: 1,
                area_model: &area_model,
                area_weighted: true,
                geom_kind: ZonalGeomKind::Polygon,
                line_len_m: None,
                total_geom_area_px: Some(1.5),
                description: "b1",
                opts: &opts,
            },
        );
        let typed = compute_typed_weighted_band_stats(
            &[10.0_f32, 20.0],
            &TypedWeightedStatsParams {
                cov: &cov,
                win_w: 2,
                win_h: 1,
                geom: WeightedGeom::Polygon {
                    area_model: &area_model,
                    total_area_px: Some(1.5),
                },
                area_weighted: true,
                description: "b1",
                opts: &opts,
            },
        );
        assert_eq!(legacy, typed);

        let line_len_m = [25.0_f64, 75.0];
        let legacy_line = compute_weighted_f64_band_stats_with_params(
            &[10.0_f64, 50.0],
            &WeightedStatsParams {
                cov: &[1.0, 1.0],
                win_w: 2,
                win_h: 1,
                area_model: &PixelAreaModel::Constant(0.0),
                area_weighted: true,
                geom_kind: ZonalGeomKind::Line,
                line_len_m: Some(&line_len_m),
                total_geom_area_px: None,
                description: "b1",
                opts: &opts,
            },
        );
        assert!((legacy_line["mean"].as_f64().unwrap() - 40.0).abs() < 1e-9);
        assert!((legacy_line["length"].as_f64().unwrap() - 100.0).abs() < 1e-9);
    }
}
