//! Weighted zonal statistics reducers, radix sort, streaming Welford accumulator,
//! and pre-rendered grid exact polygon statistics.

use cogzilla_proj::CrsModel;

use crate::band_stats::{
    BandHistogram, BandStats, StatCount, StatScalar, StatsOptions, compute_f32_band_stats,
    f32_to_sortable_u32, f64_to_sortable_u64, format_category_key, radix_sort_by_u32,
    sortable_u32_to_f32,
};
pub use crate::band_stats::sort_f32_radix;
use crate::coverage::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, GridProjector, ZonalGeomKind,
    polygon_total_area_px, polygon_union_area_px, lon_period_px, PlanarParts,
    rasterize_exact_coverage, rasterize_lines_and_points_into,
    rasterize_line_geodesic_lengths_m, snap_near_int,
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


#[inline(always)]
fn sortable_u64_to_f64(k: u64) -> f64 {
    let mask = (((k ^ 0x8000_0000_0000_0000) as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    f64::from_bits(k ^ mask)
}

trait ZonalSample: Copy {
    type SortKey: Copy + Eq;
    const HIST_DTYPE: Option<HistDtype>;
    fn to_f64(self) -> f64;
    fn to_sort_key(self) -> Self::SortKey;
    fn sort_key_to_f64(k: Self::SortKey) -> f64;
    fn sort_keys(keys: &mut [Self::SortKey]);
    fn sort_cov_vals(items: &mut [(Self::SortKey, f64)]);
    fn sort_weighted_vals(items: &mut [(Self::SortKey, f64, f64)]);
}

impl ZonalSample for f32 {
    type SortKey = u32;
    const HIST_DTYPE: Option<HistDtype> = None;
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
        radix_sort_by_u32(keys, |&k| k);
    }
    #[inline]
    fn sort_cov_vals(items: &mut [(u32, f64)]) {
        radix_sort_by_u32(items, |&(k, _)| k);
    }
    #[inline]
    fn sort_weighted_vals(items: &mut [(u32, f64, f64)]) {
        radix_sort_by_u32(items, |&(k, _, _)| k);
    }
}

impl ZonalSample for f64 {
    type SortKey = u64;
    const HIST_DTYPE: Option<HistDtype> = Some(HistDtype::Float64);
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
    /// For a clipped polygon, prepare the area model with [`PixelAreaModel::for_polygon`]
    /// while polygon-only coverage and the projected rings are available.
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

/// Geometry, weighting, and statistics configuration for weighted zonal band reducers
/// ([`compute_weighted_band_stats_with_params`] and [`compute_weighted_f64_band_stats_with_params`]).
///
/// Geometry-specific metadata (polygon [`PixelAreaModel`] or line physical lengths in metres) is
/// carried by [`WeightedGeom`] so a `Line` request can never omit `line_len_m` and silently
/// publish pixel coverage as metres.
#[derive(Debug, Clone, Copy)]
pub struct WeightedStatsParams<'a> {
    pub cov: &'a [f64],
    pub win_w: usize,
    pub win_h: usize,
    pub geom: WeightedGeom<'a>,
    pub area_weighted: bool,
    pub description: &'a str,
    pub opts: &'a StatsOptions,
}

/// Compute weighted zonal statistics for `f32` pixels using a [`WeightedStatsParams`] bundle.
pub fn compute_typed_weighted_band_stats(
    pixels: &[f32],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

/// Compute weighted zonal statistics for `f64` pixels using a [`WeightedStatsParams`] bundle,
/// preserving full 64-bit precision for `Int32`/`Uint32`/`Int64`/`Uint64`/`Float64` rasters.
pub fn compute_typed_weighted_f64_band_stats(
    pixels: &[f64],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

/// Compute weighted zonal statistics for `f32` pixels using a [`WeightedStatsParams`] bundle.
///
/// Semantics:
/// - `count`: sum of pixel coverage fractions (equals true area in pixels).
/// - `sum`: coverage-weighted sum of valid pixel values (`sum(cov_i * v_i)`).
/// - `area`: ellipsoidal ground area (m²) of the valid polygon coverage.
/// - `mean`, `std`, `median`, `percentiles`: weighted by covered ground area or line length
///   when `area_weighted` is enabled, otherwise by pixel coverage. Equal values share a
///   single midpoint in the weighted quantile CDF.
/// - `histogram`: counts weighted by pixel coverage.
/// - `min`, `max`, `unique`, `majority`, `minority`: over valid pixels with `cov > 0`.
/// - `valid_pixels`, `masked_pixels`, `valid_percent`: counts of pixels with `cov > 0`.
pub fn compute_weighted_band_stats_with_params(
    pixels: &[f32],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

/// Compute weighted zonal statistics for `f64` pixels using a [`WeightedStatsParams`] bundle,
/// preserving full 64-bit precision for `Int32`/`Uint32`/`Int64`/`Uint64`/`Float64` rasters.
pub fn compute_weighted_f64_band_stats_with_params(
    pixels: &[f64],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    compute_weighted_band_stats_inner(pixels, params)
}

fn compute_weighted_band_stats_inner<T: ZonalSample>(
    pixels: &[T],
    params: &WeightedStatsParams<'_>,
) -> serde_json::Value {
    let &WeightedStatsParams {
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
    let (mut weight_min, mut weight_max) = (f64::INFINITY, f64::NEG_INFINITY);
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

    let mut record_valid = |vf: f64, c: f64, in_pixel_set: bool, cell_area_m2: f64| {
        valid_pixels_all += 1;
        count_cov += c;
        sum_cov += c * vf;
        min_v_all = min_v_all.min(vf);
        max_v_all = max_v_all.max(vf);
        if in_pixel_set {
            valid_pixels += 1;
            min_v = min_v.min(vf);
            max_v = max_v.max(vf);
        }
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
    };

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
                masked_pixels += usize::from(in_pixel_set);
                continue;
            }
            let key_k = vs.to_sort_key();
            let cell_area_m2 = match geom {
                WeightedGeom::Polygon { area_model, .. } if const_poly_area.is_none() => {
                    let dy = i / win_w;
                    let dx = i - dy * win_w;
                    let covered_area = area_model.covered_area_at(dx, dy, c);
                    area_valid_m2 += covered_area;
                    covered_area
                }
                WeightedGeom::Line { line_len_m } => {
                    length_valid_m += line_len_m[i];
                    0.0
                }
                _ => const_poly_area.map_or(0.0, |area| c * area),
            };
            record_valid(vf, c, in_pixel_set, cell_area_m2);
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
        }
        w_total = count_cov;
        w_sum = sum_cov;
        (weight_min, weight_max) = (min_v_all, max_v_all);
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
                    masked_pixels += usize::from(in_pixel_set);
                    continue;
                }
                let mut cell_area_m2 = 0.0_f64;
                let w = match geom {
                    WeightedGeom::Polygon { area_model, .. } => {
                        cell_area_m2 = area_model.covered_area_at(dx, dy, c);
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
                w_total += w;
                w_sum += w * vf;
                if w > 0.0 {
                    weight_min = weight_min.min(vf);
                    weight_max = weight_max.max(vf);
                }
                record_valid(vf, c, in_pixel_set, cell_area_m2);
                weighted_vals.push((vs.to_sort_key(), w, c));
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

    if valid_pixels == 0 {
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

    // Center before scaling so even offsets smaller than an ulp of the output
    // mean retain their variance. Zero keeps opposite extremes in range.
    let approx_mean = w_sum / w_total;
    let mut origin = if approx_mean.is_finite() { approx_mean } else { weight_min.midpoint(weight_max) };
    if !(weight_min - origin).is_finite() || !(weight_max - origin).is_finite() {
        origin = 0.0;
    }
    let scale = (weight_max - origin).abs().max((weight_min - origin).abs());
    fn moments(
        samples: impl Iterator<Item = (f64, f64)> + Clone,
        origin: f64,
        scale: f64,
        weight: f64,
    ) -> (f64, f64) {
        if scale == 0.0 || weight == 0.0 {
            return (origin, 0.0);
        }
        let offsets = samples.filter(|&(_, w)| w > 0.0).map(|(v, w)| ((v - origin) / scale, w));
        let center = offsets.clone().map(|(d, w)| w * d).sum::<f64>() / weight;
        let var = offsets.map(|(d, w)| (w / weight) * (d - center).powi(2)).sum::<f64>();
        (scale.mul_add(center, origin), scale * var.sqrt())
    }
    let (mean, std) = if all_unit {
        moments(unit_keys.iter().map(|&k| (T::sort_key_to_f64(k), 1.0)), origin, scale, w_total)
    } else if w_eq_c {
        moments(cov_vals.iter().map(|&(k, c)| (T::sort_key_to_f64(k), c)), origin, scale, w_total)
    } else {
        moments(weighted_vals.iter().map(|&(k, w, _)| (T::sort_key_to_f64(k), w)), origin, scale, w_total)
    };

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

    // Answer all midpoint-CDF queries on the same pass that counts distinct values.
    // A run of equal values has one midpoint, regardless of how its mass was split.
    let pcts = if opts.percentiles.is_empty() { &[2.0, 98.0] } else { opts.percentiles.as_slice() };
    let mut targets: Vec<_> = std::iter::once(&50.0).chain(pcts).enumerate()
        .map(|(i, &p)| ((p / 100.0).clamp(0.0, 1.0) * w_total, i)).collect();
    targets.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut quantiles = vec![0.0; targets.len()];
    let mut queries = targets.into_iter().peekable();
    let (mut cum, mut prev_mid, mut prev_v) = (0.0, 0.0, 0.0);
    let set_thresh = if use_set_eps { PIXEL_SET_EPS } else { COV_EPS };
    let mut unique_count = 0usize;
    let (mut maj_val, mut maj_w) = (min_v, -1.0);
    let (mut min_val_freq, mut min_w) = (min_v, f64::INFINITY);
    let mut record_group = |k, mass: f64, set_cov: f64| {
        let v = T::sort_key_to_f64(k);
        if set_cov > 0.0 {
            unique_count += 1;
            if set_cov > maj_w {
                (maj_val, maj_w) = (v, set_cov);
            }
            if set_cov < min_w {
                (min_val_freq, min_w) = (v, set_cov);
            }
        }
        if mass > 0.0 {
            let mid = cum + 0.5 * mass;
            while let Some((target, i)) = queries.next_if(|&(target, _)| target <= mid) {
                quantiles[i] = if cum == 0.0 {
                    v
                } else {
                    let t = ((target - prev_mid) / (mid - prev_mid)).clamp(0.0, 1.0);
                    if prev_v < 0.0 && v > 0.0 {
                        (1.0 - t) * prev_v + t * v
                    } else {
                        prev_v + t * (v - prev_v)
                    }
                };
            }
            cum += mass;
            prev_mid = mid;
            prev_v = v;
        }
    };
    if all_unit {
        for group in unit_keys.chunk_by(|a, b| a == b) {
            record_group(group[0], group.len() as f64, group.len() as f64);
        }
    } else if w_eq_c {
        for group in cov_vals.chunk_by(|a, b| a.0 == b.0) {
            let mass = group.iter().map(|e| e.1).sum();
            let set_cov = group.iter().map(|e| e.1).filter(|&c| c > set_thresh).sum();
            record_group(group[0].0, mass, set_cov);
        }
    } else {
        for group in weighted_vals.chunk_by(|a, b| a.0 == b.0) {
            let mass = group.iter().map(|e| e.1).sum();
            let set_cov = group.iter().map(|e| e.2).filter(|&c| c > set_thresh).sum();
            record_group(group[0].0, mass, set_cov);
        }
    }
    for (_, i) in queries {
        quantiles[i] = prev_v;
    }

    let count_out = snap_count(count_cov);
    let (histogram, categories, category_areas) = if is_categorical {
        // T2 + T4: categorical histogram and `categories` always report exact coverage counts
        // summing to `count` (preserving float keys on float rasters), and `category_areas`
        // reports per-class ground area in m² (summing to `area`) for polygons.
        let mut cat_counts: Vec<f64> = Vec::new();
        let mut cat_vals: Vec<f64> = Vec::new();
        let mut cats_obj = serde_json::Map::new();
        let mut cat_areas_obj = serde_json::Map::new();
        let mut push_cat = |val: f64, cov_c: f64, area_c: f64| {
            let cc = snap_count(cov_c);
            let kstr = format_category_key(val);
            cat_counts.push(cc);
            cat_vals.push(val);
            cats_obj.insert(kstr.clone(), serde_json::json!(cc));
            if geom_kind == ZonalGeomKind::Polygon {
                cat_areas_obj.insert(kstr, serde_json::json!(area_c));
            }
        };
        if let Some(ref cats) = opts.categories
            && !cats.is_empty()
        {
            for &c_val in cats {
                let key = OrderedF64::new(c_val);
                let (cov_c, area_c) = cat_map.get(&key).copied().unwrap_or((0.0, 0.0));
                push_cat(key.0, cov_c, area_c);
            }
        } else {
            for (key, (cov_c, area_c)) in cat_map {
                push_cat(key.0, cov_c, area_c);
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
        let dtype = opts.hist_dtype.or(T::HIST_DTYPE).unwrap_or_else(|| {
            if all_unit {
                HistDtype::infer(unit_keys.iter().map(|&k| T::sort_key_to_f64(k) as f32))
            } else if w_eq_c {
                HistDtype::infer(cov_vals.iter().map(|&(k, _)| T::sort_key_to_f64(k) as f32))
            } else {
                HistDtype::infer(weighted_vals.iter().map(|&(k, _, _)| T::sort_key_to_f64(k) as f32))
            }
        });
        let edges = opts.histogram_bin_edges(Some((min_v, max_v)), dtype);
        let histogram = BandHistogram::from_edges(edges, |edges| {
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
            BandHistogram::NumericFloat(hist_w, edges)
        });
        (histogram, None, None)
    };
    let (area, length) = match geom_kind {
        ZonalGeomKind::Polygon => (Some(Some(area_valid_m2)), None),
        ZonalGeomKind::Line => (Some(None), Some(length_valid_m)),
        ZonalGeomKind::Point => (Some(None), None),
    };
    BandStats {
        min: Some(StatScalar::F64(min_v)),
        max: Some(StatScalar::F64(max_v)),
        mean: (w_total > 0.0).then_some(mean),
        count: StatCount::Float(count_out),
        sum: sum_cov,
        std: (w_total > 0.0).then_some(std),
        median: (w_total > 0.0).then_some(StatScalar::F64(quantiles[0])),
        majority: Some(StatScalar::F64(maj_val)),
        minority: Some(StatScalar::F64(min_val_freq)),
        unique: StatCount::Float(unique_count as f64),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels_out),
        valid_pixels: StatCount::Float(valid_pixels as f64),
        percentiles: pcts.iter().zip(&quantiles[1..])
            .map(|(&p, &v)| (p, (w_total > 0.0).then_some(StatScalar::F64(v)))).collect(),
        histogram,
        categories,
        category_areas,
        area,
        length,
        description: (!description.is_empty()).then(|| description.to_string()),
    }
    .to_json()
}

/// Snap near-integer coverage totals while preserving positive subpixel counts.
#[inline]
pub fn snap_count(c: f64) -> f64 {
    if c < 0.5 { c } else { snap_near_int(c) }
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
        if masked_pixels == 0 && diff <= 1e-6 * poly_area {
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
    w_anchor: Option<f64>,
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
            w_anchor: None,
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
        self.w_anchor = None;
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
            let anchor = *self.w_anchor.get_or_insert(v);
            let u = v - anchor;
            let new_w = self.w_total + weight;
            let delta = u - self.w_mean;
            self.w_mean += (weight / new_w) * delta;
            self.w_m2 += weight * delta * (u - self.w_mean);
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
            let count_out = snap_count(self.count_cov);
            let mean = self.w_anchor.unwrap_or(0.0) + self.w_mean;
            obj.insert("min".into(), serde_json::json!(min_v));
            obj.insert("max".into(), serde_json::json!(max_v));
            obj.insert("mean".into(), serde_json::json!(mean));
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
) -> Result<serde_json::Value, crate::ZonalError> {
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
) -> Result<serde_json::Value, crate::ZonalError> {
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
) -> Result<serde_json::Value, crate::ZonalError> {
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
) -> Result<serde_json::Value, crate::ZonalError> {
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
    eval_plane: impl Fn(&[T], &WeightedStatsParams<'_>) -> serde_json::Value,
) -> Result<serde_json::Value, crate::ZonalError> {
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
    let Ok(proj) = GridProjector::from_affine(p2c, win_w, win_h, grid_crs) else {
        let mut out = serde_json::Map::new();
        for &(key, desc, _) in planes {
            out.insert(key.to_string(), compute_f32_band_stats(&[], desc, opts));
        }
        return Ok(serde_json::Value::Object(out));
    };
    let mut polys_px: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(pm.polygons.len());
    let mut total_poly_area_px_val = 0.0_f64;
    let mut planar = PlanarParts::new(pm.polygons.len(), lon_period_px(&p2c, proj.is_geo));
    let project = |poly: &Vec<Vec<(f64, f64)>>, shift: f64| -> Vec<Vec<(f64, f64)>> {
        poly.iter().map(|ring| proj.project_grid_path(ring, shift, true)).collect()
    };
    for poly in &pm.polygons {
        let shifts = poly
            .first()
            .map(|outer| proj.lon_shifts(outer))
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
        for shift in proj.lon_shifts(line) {
            lines_px.push(proj.project_grid_path(line, shift, false));
        }
    }
    let mut pts_px: Vec<(f64, f64)> = Vec::with_capacity(pm.points.len());
    for &(lo, la) in &pm.points {
        pts_px.push(proj.lonlat_to_pixel_raw(lo, la, proj.shift_point_lon(lo) - lo));
    }

    let mut cov = rasterize_exact_coverage(&polys_px, &[], &[], 0, 0, win_w, win_h);
    let geom = match geom_kind {
        ZonalGeomKind::Polygon => {
            let area_model = PixelAreaModel::build(grid_crs, &p2c, 0, 0, win_w, win_h)
                .for_polygon(&polys_px, &cov, [0, 0], win_w, !lines_px.is_empty() || !pts_px.is_empty(), |x, y| {
                    let (sx, sy) = p2c.forward(x, y);
                    grid_crs.to_lonlat_deg(sx, sy)
                })?;
            let total_area_px = Some(polygon_union_area_px(
                &planar.polys_px,
                total_poly_area_px_val,
                planar.lon_period_px,
                planar.coverage_matches().then_some(&cov[..]),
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
            let line_len_m = rasterize_line_geodesic_lengths_m(
                &lines_px,
                grid_crs,
                &p2c,
                0,
                0,
                win_w,
                win_h,
            )?;
            PreparedZonalGeom::Line { line_len_m }
        }
        ZonalGeomKind::Point => PreparedZonalGeom::Point,
    };

    rasterize_lines_and_points_into(
        &lines_px, &pts_px, !polys_px.is_empty(), 0, 0, win_w, win_h, &mut cov,
    );
    let mut out = serde_json::Map::new();
    for &(key, desc, plane) in planes {
        out.insert(
            key.to_string(),
            eval_plane(
                plane,
                &WeightedStatsParams {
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
    Ok(serde_json::Value::Object(out))
}


#[cfg(test)]
mod tests;
