//! Streaming single-pass `f64` temporal reductions for 3-D and `?sel=`-pinned N-D Zarr cubes (#729, #797).
//!
//! Accumulates per-pixel state across chunk-ordered time slices in $O(W \times H)$ memory for
//! Welford moments/trends (`mean`, `std`, `min`, `max`, `trend_slope`, `anomaly`, `zscore`),
//! single-pass $3\times 3$ normal-equation harmonic regression (`harmonic_amp`, `harmonic_phase`,
//! `deseasonalized_anomaly`), threshold climate indices (`count_above`, `count_below`,
//! `degree_days`), and bounded non-parametric median pairwise slope (`theil_sen`, $T \le 256$).

use cogzilla_codec::{BandData, BlockStats, DecodedBand};

use crate::sel::CfTimeUnits;
use crate::{SampleType, ZarrError};

pub(crate) fn compute_stats_f64(data: &[f64], stride: usize, vw: usize, vh: usize) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for r in 0..vh {
        let row = &data[r * stride..r * stride + vw];
        for &v in row {
            if v.is_nan() {
                no_nodata = false;
            } else {
                all_nodata = false;
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min: min as f32,
            max: max as f32,
        }
    }
}

pub use cogzilla_raster::TemporalOp;

/// Maximum number of time slices permitted for `TemporalOp::TheilSen` ($O(T^2)$ pairs/pixel).
pub const MAX_THEIL_SEN_SLICES: usize = 256;

/// Determinant / scaled-pivot conditioning threshold for the $3\times 3$ harmonic normal matrix.
const HARMONIC_DET_EPS: f64 = 1e-12;

/// Parse a `temporal_op` query parameter into [`TemporalOp`], returning a [`ZarrError`] on unknown ops.
pub fn parse_temporal_op(raw: &str) -> Result<TemporalOp, ZarrError> {
    TemporalOp::from_str_opt(raw).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!(
            "unsupported temporal_op {raw:?} (expected mean, std, min, max, trend_slope, anomaly, zscore, harmonic_amp, harmonic_phase, deseasonalized_anomaly, theil_sen, count_above, count_below, or degree_days)"
        ),
    })
}

/// Runtime options decoupled from [`TemporalOp`] (`threshold` for threshold indices, slice cap
/// for `theil_sen`, and annual angular frequency $\omega$ for harmonic regression).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalParams {
    pub threshold: Option<f64>,
    pub max_theil_sen_slices: usize,
    pub harmonic_omega: Option<f64>,
}

impl Default for TemporalParams {
    fn default() -> Self {
        Self {
            threshold: None,
            max_theil_sen_slices: MAX_THEIL_SEN_SLICES,
            harmonic_omega: None,
        }
    }
}

impl TemporalParams {
    /// Validate runtime options for `op` and `num_slices` before issuing any chunk fetches.
    pub fn validate_for_op(&self, op: TemporalOp, num_slices: usize) -> Result<(), ZarrError> {
        if op.requires_threshold() && !self.threshold.is_some_and(f64::is_finite) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "temporal operation '{}' requires an explicit finite 'threshold' parameter",
                    op.as_str()
                ),
            });
        }
        if op == TemporalOp::TheilSen && num_slices > self.max_theil_sen_slices {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "temporal operation 'theil_sen' is bounded to at most {} time slices, got {}",
                    self.max_theil_sen_slices, num_slices
                ),
            });
        }
        if op.is_harmonic() && !self.harmonic_omega.is_some_and(|w| w.is_finite() && w > 0.0) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "temporal operation '{}' requires CF time metadata with time decoding enabled",
                    op.as_str()
                ),
            });
        }
        Ok(())
    }
}

/// Derive the annual angular frequency $\omega = 2\pi / P_{\text{year}}$ matching
/// [`normalize_temporal_slices`]'s `TrendUnit` scaling and CF calendar length.
pub fn harmonic_angular_freq(
    unit: TrendUnit,
    cf_time: Option<&CfTimeUnits>,
) -> Result<f64, ZarrError> {
    let Some(cf) = cf_time else {
        return Err(ZarrError::InvalidSelection {
            detail: "harmonic temporal operation requires CF time metadata with a 'units' attribute and time decoding enabled".into(),
        });
    };
    match unit {
        TrendUnit::Year => Ok(2.0 * std::f64::consts::PI),
        TrendUnit::Day => Ok(2.0 * std::f64::consts::PI / cf.calendar.days_per_year()),
        TrendUnit::Step => Err(ZarrError::InvalidSelection {
            detail: "harmonic temporal operation requires a calendar trend unit ('year' or 'day', not 'step')"
                .into(),
        }),
    }
}

/// Time axis unit used as the denominator for `trend_slope` regression (`units / <trend_unit>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrendUnit {
    Year,
    Day,
    Step,
}

impl TrendUnit {
    pub fn parse(raw: &str) -> Result<Self, ZarrError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "year" | "years" | "yr" => Ok(Self::Year),
            "day" | "days" | "d" => Ok(Self::Day),
            "step" | "steps" => Ok(Self::Step),
            other => Err(ZarrError::InvalidSelection {
                detail: format!("unsupported trend_unit {other:?} (expected year, day, or step)"),
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Day => "day",
            Self::Step => "step",
        }
    }
}

/// A resolved slice along the temporal/extra axis with centered timestamp coordinate and
/// chronological-end marker (`is_last`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalSlice {
    pub slice_idx: usize,
    pub t_val: f64,
    /// Duration represented by this sample, in days.
    pub duration_days: f64,
    pub is_last: bool,
}

/// Resolve the effective [`TrendUnit`], defaulting to `Year` for CF-decoded time axes and `Step`
/// for unitless axes.
pub fn resolve_trend_unit(
    requested: Option<TrendUnit>,
    cf_time: Option<&CfTimeUnits>,
) -> Result<TrendUnit, ZarrError> {
    match (requested, cf_time) {
        (Some(TrendUnit::Year), None) | (Some(TrendUnit::Day), None) => Err(ZarrError::InvalidSelection {
            detail: "calendar trend unit ('year' or 'day') requires a CF time coordinate with a 'units' attribute (use 'step' for unitless axes)".into(),
        }),
        (Some(u), _) => Ok(u),
        (None, Some(_)) => Ok(TrendUnit::Year),
        (None, None) => Ok(TrendUnit::Step),
    }
}

/// Center timestamps relative to the earliest chronological step and mark the chronologically latest
/// step (`is_last`) regardless of whether the array stores time ascending or descending.
pub fn normalize_temporal_slices(
    slices: &[(usize, f64)],
    unit: TrendUnit,
    cf_time: Option<&CfTimeUnits>,
) -> Result<Vec<TemporalSlice>, ZarrError> {
    if slices.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: "temporal reduction matched zero coordinate slices".into(),
        });
    }
    for &(idx, t) in slices {
        if !t.is_finite() {
            return Err(ZarrError::InvalidSel {
                detail: format!("non-finite coordinate value at slice index {idx}"),
            });
        }
    }

    let days_per_unit = cf_time.map_or(1.0, |cf| cf.step_seconds / 86400.0);
    let scale = match (unit, cf_time) {
        (TrendUnit::Step, _) => 1.0,
        (TrendUnit::Day, Some(_)) => days_per_unit,
        (TrendUnit::Year, Some(cf)) => days_per_unit / cf.calendar.days_per_year(),
        (_, None) => {
            return Err(ZarrError::InvalidSelection {
                detail: "calendar trend unit ('year' or 'day') requires CF time metadata".into(),
            });
        }
    };
    let mut sorted = slices.to_vec();
    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut out = Vec::with_capacity(sorted.len());
    let mut last_duration_days = 1.0;
    for (i, &(slice_idx, t)) in sorted.iter().enumerate() {
        // Interpret CF samples as interval starts. At the last timestamp repeat the
        // previous nonzero interval. Without spacing, retain the one-day convention.
        let duration_days = match (cf_time, sorted.get(i + 1)) {
            (Some(_), Some(&(_, next))) => {
                let days = (next - t) * days_per_unit;
                if days > 0.0 {
                    last_duration_days = days;
                }
                days
            }
            _ => last_duration_days,
        };
        out.push(TemporalSlice {
            slice_idx,
            t_val: if unit == TrendUnit::Step { i as f64 } else { (t - sorted[0].1) * scale },
            duration_days,
            is_last: i + 1 == sorted.len(),
        });
    }

    // Sort by physical slice index so chunk streaming visits each time chunk monotonically.
    out.sort_by_key(|s| s.slice_idx);
    Ok(out)
}

/// Accumulated normal-equation sums for a per-pixel $3 \times 3$ harmonic system.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HarmonicNormalSums {
    pub(crate) n: u32,
    pub(crate) sum_c: f64,
    pub(crate) sum_s: f64,
    pub(crate) sum_cc: f64,
    pub(crate) sum_cs: f64,
    pub(crate) sum_ss: f64,
    pub(crate) sum_y: f64,
    pub(crate) sum_cy: f64,
    pub(crate) sum_sy: f64,
}

/// Solve the per-pixel $3 \times 3$ harmonic normal system
/// $A [\hat{c}_0, \hat{c}_1, \hat{s}_1]^T = b$ via partial-pivoted Gaussian elimination in `f64`.
/// Returns `None` when $n < 3$, $|\det(A)| < 10^{-12}$, or scaled pivot conditioning fails.
pub(crate) fn solve_harmonic_3x3(sums: HarmonicNormalSums) -> Option<[f64; 3]> {
    let HarmonicNormalSums {
        n,
        sum_c,
        sum_s,
        sum_cc,
        sum_cs,
        sum_ss,
        sum_y,
        sum_cy,
        sum_sy,
    } = sums;
    if n < 3 {
        return None;
    }
    let mut a = [
        [f64::from(n), sum_c, sum_s],
        [sum_c, sum_cc, sum_cs],
        [sum_s, sum_cs, sum_ss],
    ];
    let mut b = [sum_y, sum_cy, sum_sy];

    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !det.is_finite() || det.abs() < HARMONIC_DET_EPS {
        return None;
    }

    let mut scales = [
        a[0][0].abs().max(a[0][1].abs()).max(a[0][2].abs()),
        a[1][0].abs().max(a[1][1].abs()).max(a[1][2].abs()),
        a[2][0].abs().max(a[2][1].abs()).max(a[2][2].abs()),
    ];

    for k in 0..3 {
        let mut best_row = k;
        let mut best_ratio = 0.0_f64;
        for i in k..3 {
            let s = scales[i];
            if s == 0.0 {
                continue;
            }
            let ratio = a[i][k].abs() / s;
            if ratio > best_ratio {
                best_ratio = ratio;
                best_row = i;
            }
        }
        if best_ratio < HARMONIC_DET_EPS || !best_ratio.is_finite() {
            return None;
        }
        if best_row != k {
            a.swap(k, best_row);
            b.swap(k, best_row);
            scales.swap(k, best_row);
        }
        let pivot = a[k][k];
        if !pivot.is_finite() || pivot == 0.0 {
            return None;
        }
        for i in (k + 1)..3 {
            let factor = a[i][k] / pivot;
            if factor == 0.0 {
                continue;
            }
            for j in (k + 1)..3 {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }

    let x2 = b[2] / a[2][2];
    let x1 = (b[1] - a[1][2] * x2) / a[1][1];
    let x0 = (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0];
    if x0.is_finite() && x1.is_finite() && x2.is_finite() {
        Some([x0, x1, x2])
    } else {
        None
    }
}

/// Evaluate the exact median pairwise slope (Theil-Sen estimator) using `slopes` as reusable scratch.
fn solve_theil_sen(pts: &[(f64, f64)], slopes: &mut Vec<f64>) -> f64 {
    if pts.len() < 2 {
        return f64::NAN;
    }
    slopes.clear();
    for i in 0..pts.len() {
        let (ti, yi) = pts[i];
        for &(tj, yj) in &pts[(i + 1)..] {
            let dt = tj - ti;
            if ti != tj {
                let s = (yj - yi) / dt;
                if s.is_finite() {
                    slopes.push(s);
                }
            }
        }
    }
    let m = slopes.len();
    if m == 0 {
        return f64::NAN;
    }
    if m % 2 == 1 {
        let (_, med, _) = slopes.select_nth_unstable_by(m / 2, f64::total_cmp);
        *med
    } else {
        let (_, hi, _) = slopes.select_nth_unstable_by(m / 2, f64::total_cmp);
        let hi_val = *hi;
        let lo_val = slopes[..m / 2]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        lo_val.midpoint(hi_val)
    }
}

/// Per-chunk streaming `f64` temporal accumulator across Welford, harmonic, threshold, and
/// bounded Theil-Sen modes.
pub(crate) struct TileTemporalAccumulator {
    op: TemporalOp,
    tw: usize,
    th: usize,
    vw: usize,
    vh: usize,
    threshold: f64,
    omega: f64,
    n: Vec<u32>,
    // First finite response per pixel for centered moments and harmonic fits.
    origin_y: Vec<f64>,
    mean_y: Vec<f64>,
    m2_y: Vec<f64>,
    mean_t: Vec<f64>,
    m2_t: Vec<f64>,
    c_ty: Vec<f64>,
    last_y: Vec<f64>,
    last_t: Vec<f64>,
    sum_c: Vec<f64>,
    sum_s: Vec<f64>,
    sum_cc: Vec<f64>,
    sum_cs: Vec<f64>,
    sum_ss: Vec<f64>,
    sum_y: Vec<f64>,
    sum_cy: Vec<f64>,
    sum_sy: Vec<f64>,
    theil_sen_pts: Vec<Vec<(f64, f64)>>,
}

#[cfg(test)]
pub(crate) type TileWelford = TileTemporalAccumulator;

impl TileTemporalAccumulator {
    #[cfg(test)]
    fn new(op: TemporalOp, tw: usize, th: usize, vw: usize, vh: usize) -> Self {
        Self::new_with_params(op, &TemporalParams::default(), tw, th, vw, vh)
    }

    pub(crate) fn new_with_params(
        op: TemporalOp,
        params: &TemporalParams,
        tw: usize,
        th: usize,
        vw: usize,
        vh: usize,
    ) -> Self {
        let len = tw * th;
        let need_mean_y = matches!(
            op,
            TemporalOp::Mean
                | TemporalOp::Min
                | TemporalOp::Max
                | TemporalOp::Std
                | TemporalOp::Anomaly
                | TemporalOp::Zscore
                | TemporalOp::TrendSlope
                | TemporalOp::CountAbove
                | TemporalOp::CountBelow
                | TemporalOp::DegreeDays
        );
        let need_m2y = matches!(op, TemporalOp::Std | TemporalOp::Zscore);
        let need_last_y = matches!(
            op,
            TemporalOp::Anomaly | TemporalOp::Zscore | TemporalOp::DeseasonalizedAnomaly
        );
        let need_last_t = op == TemporalOp::DeseasonalizedAnomaly;
        let need_trend = op == TemporalOp::TrendSlope;
        let need_harmonic = op.is_harmonic();
        let need_theil_sen = op == TemporalOp::TheilSen;
        Self {
            op,
            tw,
            th,
            vw,
            vh,
            threshold: params.threshold.unwrap_or(0.0),
            omega: params.harmonic_omega.unwrap_or(2.0 * std::f64::consts::PI),
            n: vec![0; len],
            origin_y: if need_harmonic || need_trend || need_last_y || need_m2y || op == TemporalOp::Mean {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            mean_y: if need_mean_y { vec![0.0; len] } else { Vec::new() },
            m2_y: if need_m2y { vec![0.0; len] } else { Vec::new() },
            mean_t: if need_trend { vec![0.0; len] } else { Vec::new() },
            m2_t: if need_trend { vec![0.0; len] } else { Vec::new() },
            c_ty: if need_trend { vec![0.0; len] } else { Vec::new() },
            last_y: if need_last_y { vec![f64::NAN; len] } else { Vec::new() },
            last_t: if need_last_t { vec![f64::NAN; len] } else { Vec::new() },
            sum_c: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_s: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_cc: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_cs: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_ss: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_y: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_cy: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            sum_sy: if need_harmonic { vec![0.0; len] } else { Vec::new() },
            theil_sen_pts: if need_theil_sen {
                vec![Vec::new(); len]
            } else {
                Vec::new()
            },
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn update_pixel(&mut self, idx: usize, y: f64, t_val: f64, is_last: bool) {
        let (sin_wt, cos_wt) = if self.op.is_harmonic() {
            (self.omega * t_val).sin_cos()
        } else {
            (0.0, 0.0)
        };
        self.update_pixel_with_trig(idx, TemporalSample::Float(y), t_val, (sin_wt, cos_wt), is_last, 1.0);
    }

    #[inline(always)]
    pub(crate) fn update_pixel_with_trig(
        &mut self,
        idx: usize,
        sample: TemporalSample,
        t_val: f64,
        (sin_wt, cos_wt): (f64, f64),
        is_last: bool,
        duration_days: f64,
    ) {
        if let TemporalSample::Integer(raw) = sample {
            let matches = match self.op {
                TemporalOp::CountAbove => Some(raw > self.threshold.floor() as i128),
                TemporalOp::CountBelow => Some(raw < self.threshold.ceil() as i128),
                _ => None,
            };
            if let Some(matches) = matches {
                self.mean_y[idx] += f64::from(matches);
                self.n[idx] += 1;
                return;
            }
        }
        let mut y = sample.as_f64();
        if !y.is_finite() {
            return;
        }
        if !self.origin_y.is_empty() {
            if self.n[idx] == 0 {
                self.origin_y[idx] = y;
            }
            y -= self.origin_y[idx];
        }
        if is_last && !self.last_y.is_empty() {
            self.last_y[idx] = y;
            if !self.last_t.is_empty() {
                self.last_t[idx] = t_val;
            }
        }
        match self.op {
            TemporalOp::Min => {
                if self.n[idx] == 0 || y < self.mean_y[idx] {
                    self.mean_y[idx] = y;
                }
                self.n[idx] += 1;
            }
            TemporalOp::Max => {
                if self.n[idx] == 0 || y > self.mean_y[idx] {
                    self.mean_y[idx] = y;
                }
                self.n[idx] += 1;
            }
            TemporalOp::Mean | TemporalOp::Std | TemporalOp::Anomaly | TemporalOp::Zscore => {
                let n = self.n[idx] + 1;
                self.n[idx] = n;
                let dy = y - self.mean_y[idx];
                self.mean_y[idx] += dy / f64::from(n);
                if !self.m2_y.is_empty() {
                    let dy2 = y - self.mean_y[idx];
                    self.m2_y[idx] += dy * dy2;
                }
            }
            TemporalOp::TrendSlope => {
                let n = self.n[idx] + 1;
                self.n[idx] = n;
                let n_f = f64::from(n);
                let dt = t_val - self.mean_t[idx];
                let dy = y - self.mean_y[idx];
                self.mean_t[idx] += dt / n_f;
                self.mean_y[idx] += dy / n_f;
                let dt2 = t_val - self.mean_t[idx];
                let dy2 = y - self.mean_y[idx];
                self.m2_t[idx] += dt * dt2;
                self.c_ty[idx] += dt * dy2;
            }
            TemporalOp::HarmonicAmp
            | TemporalOp::HarmonicPhase
            | TemporalOp::DeseasonalizedAnomaly => {
                self.n[idx] += 1;
                self.sum_c[idx] += cos_wt;
                self.sum_s[idx] += sin_wt;
                self.sum_cc[idx] += cos_wt * cos_wt;
                self.sum_cs[idx] += cos_wt * sin_wt;
                self.sum_ss[idx] += sin_wt * sin_wt;
                self.sum_y[idx] += y;
                self.sum_cy[idx] += cos_wt * y;
                self.sum_sy[idx] += sin_wt * y;
            }
            TemporalOp::TheilSen => {
                self.n[idx] += 1;
                self.theil_sen_pts[idx].push((t_val, y));
            }
            TemporalOp::CountAbove => {
                if y > self.threshold {
                    self.mean_y[idx] += 1.0;
                }
                self.n[idx] += 1;
            }
            TemporalOp::CountBelow => {
                if y < self.threshold {
                    self.mean_y[idx] += 1.0;
                }
                self.n[idx] += 1;
            }
            TemporalOp::DegreeDays => {
                if y > self.threshold {
                    self.mean_y[idx] += (y - self.threshold) * duration_days;
                }
                self.n[idx] += 1;
            }
        }
    }

    pub(crate) fn finalize(self) -> Option<DecodedBand> {
        let mut out = vec![f64::NAN; self.tw * self.th].into_boxed_slice();
        let mut slope_scratch = Vec::new();
        for r in 0..self.vh {
            for c in 0..self.vw {
                let idx = r * self.tw + c;
                let n = self.n[idx];
                out[idx] = match self.op {
                    TemporalOp::Mean => {
                        if n == 0 {
                            f64::NAN
                        } else {
                            self.origin_y[idx] + self.mean_y[idx]
                        }
                    }
                    TemporalOp::Min
                    | TemporalOp::Max
                    | TemporalOp::CountAbove
                    | TemporalOp::CountBelow
                    | TemporalOp::DegreeDays => {
                        if n == 0 {
                            f64::NAN
                        } else {
                            self.mean_y[idx]
                        }
                    }
                    TemporalOp::Std => {
                        if n == 0 {
                            f64::NAN
                        } else {
                            (self.m2_y[idx] / f64::from(n)).max(0.0).sqrt()
                        }
                    }
                    TemporalOp::Anomaly => {
                        let last = self.last_y[idx];
                        if n == 0 || !last.is_finite() {
                            f64::NAN
                        } else {
                            last - self.mean_y[idx]
                        }
                    }
                    TemporalOp::Zscore => {
                        let last = self.last_y[idx];
                        if n < 2 || !last.is_finite() {
                            f64::NAN
                        } else {
                            let std = (self.m2_y[idx] / f64::from(n)).max(0.0).sqrt();
                            if std == 0.0 || !std.is_finite() {
                                f64::NAN
                            } else {
                                (last - self.mean_y[idx]) / std
                            }
                        }
                    }
                    TemporalOp::TrendSlope => {
                        if n < 2
                            || self.m2_t[idx] <= 0.0
                            || !self.m2_t[idx].is_finite()
                            || !self.c_ty[idx].is_finite()
                        {
                            f64::NAN
                        } else {
                            self.c_ty[idx] / self.m2_t[idx]
                        }
                    }
                    TemporalOp::HarmonicAmp => solve_harmonic_3x3(HarmonicNormalSums {
                        n,
                        sum_c: self.sum_c[idx],
                        sum_s: self.sum_s[idx],
                        sum_cc: self.sum_cc[idx],
                        sum_cs: self.sum_cs[idx],
                        sum_ss: self.sum_ss[idx],
                        sum_y: self.sum_y[idx],
                        sum_cy: self.sum_cy[idx],
                        sum_sy: self.sum_sy[idx],
                    })
                    .map_or(f64::NAN, |[_, c1, s1]| c1.hypot(s1)),
                    TemporalOp::HarmonicPhase => solve_harmonic_3x3(HarmonicNormalSums {
                        n,
                        sum_c: self.sum_c[idx],
                        sum_s: self.sum_s[idx],
                        sum_cc: self.sum_cc[idx],
                        sum_cs: self.sum_cs[idx],
                        sum_ss: self.sum_ss[idx],
                        sum_y: self.sum_y[idx],
                        sum_cy: self.sum_cy[idx],
                        sum_sy: self.sum_sy[idx],
                    })
                    .map_or(f64::NAN, |[_, c1, s1]| {
                        if c1 == 0.0 && s1 == 0.0 {
                            0.0
                        } else {
                            s1.atan2(c1)
                        }
                    }),
                    TemporalOp::DeseasonalizedAnomaly => {
                        let last_y = self.last_y[idx];
                        let last_t = self.last_t[idx];
                        if !last_y.is_finite() || !last_t.is_finite() {
                            f64::NAN
                        } else {
                            solve_harmonic_3x3(HarmonicNormalSums {
                                n,
                                sum_c: self.sum_c[idx],
                                sum_s: self.sum_s[idx],
                                sum_cc: self.sum_cc[idx],
                                sum_cs: self.sum_cs[idx],
                                sum_ss: self.sum_ss[idx],
                                sum_y: self.sum_y[idx],
                                sum_cy: self.sum_cy[idx],
                                sum_sy: self.sum_sy[idx],
                            })
                            .map_or(f64::NAN, |[c0, c1, s1]| {
                                let (sin_l, cos_l) = (self.omega * last_t).sin_cos();
                                last_y - (c0 + c1 * cos_l + s1 * sin_l)
                            })
                        }
                    }
                    TemporalOp::TheilSen => {
                        solve_theil_sen(&self.theil_sen_pts[idx], &mut slope_scratch)
                    }
                };
            }
        }
        let stats = compute_stats_f64(&out, self.tw, self.vw, self.vh);
        if stats.all_nodata {
            return None;
        }
        Some(DecodedBand {
            data: BandData::F64(out),
            width: self.vw as u32,
            height: self.vh as u32,
            stats,
        })
    }
}

/// Keep unscaled 64-bit integers exact through masking and threshold comparisons.
#[derive(Clone, Copy)]
pub(crate) enum TemporalSample {
    Integer(i128),
    Float(f64),
}

impl TemporalSample {
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Integer(n) => n as f64,
            Self::Float(y) => y,
        }
    }
}

/// Decode one sample from native-endian Zarr bytes, turning any matching nodata into `NaN`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_temporal_sample(
    bytes: &[u8],
    elem_idx: usize,
    dtype: SampleType,
    nodata: &[f64],
    nd_f16: &[f32],
    exact_int64_nodata: Option<&crate::reader::ExactInt64NodataList>,
    complex_nodata: &[(f64, f64)],
    scale_offset: Option<(f64, f64)>,
    valid_range: crate::reader::ValidRangeFilter,
) -> TemporalSample {
    let check_f64 = |v: f64| -> f64 {
        if nodata.contains(&v) || valid_range.rejects_f64(v) {
            f64::NAN
        } else {
            v
        }
    };
    let check_complex = |re: f64, im: f64, f32_cmp: bool| -> f64 {
        let is_nd = !re.is_finite()
            || !im.is_finite()
            || nodata.iter().any(|&nd| re == nd && (im == 0.0 || im == nd))
            || complex_nodata.iter().any(|&(nr, ni)| {
                !nr.is_nan()
                    && !ni.is_nan()
                    && if f32_cmp {
                        (re as f32) == (nr as f32) && (im as f32) == (ni as f32)
                    } else {
                        re == nr && im == ni
                    }
            });
        if is_nd { f64::NAN } else { re.hypot(im) }
    };
    let raw = match dtype {
        SampleType::Uint8 | SampleType::Bool => check_f64(f64::from(bytes[elem_idx])),
        SampleType::Int8 => check_f64(f64::from(bytes[elem_idx] as i8)),
        SampleType::Uint16 => check_f64(f64::from(u16::from_ne_bytes(bytes.as_chunks::<2>().0[elem_idx]))),
        SampleType::Int16 => check_f64(f64::from(i16::from_ne_bytes(bytes.as_chunks::<2>().0[elem_idx]))),
        SampleType::Float16 => {
            let v = half::f16::from_bits(u16::from_ne_bytes(bytes.as_chunks::<2>().0[elem_idx])).to_f32();
            if nd_f16.contains(&v) || valid_range.rejects_f64(f64::from(v)) {
                f64::NAN
            } else {
                f64::from(v)
            }
        }
        SampleType::Float32 => {
            let v = f32::from_ne_bytes(bytes.as_chunks::<4>().0[elem_idx]);
            if nodata.iter().any(|&nd| (nd as f32) == v) || valid_range.rejects_f64(f64::from(v)) {
                f64::NAN
            } else {
                f64::from(v)
            }
        }
        SampleType::Int32 => check_f64(f64::from(i32::from_ne_bytes(bytes.as_chunks::<4>().0[elem_idx]))),
        SampleType::Uint32 => check_f64(f64::from(u32::from_ne_bytes(bytes.as_chunks::<4>().0[elem_idx]))),
        SampleType::Int64 => {
            let raw = i64::from_ne_bytes(bytes.as_chunks::<8>().0[elem_idx]);
            let is_nd = match exact_int64_nodata {
                Some(crate::reader::ExactInt64NodataList::I64(list)) => list.contains(&raw),
                _ => nodata
                    .iter()
                    .any(|&nd| crate::reader::exact_i64_from_f64(nd) == Some(raw)),
            };
            if is_nd || valid_range.rejects_i64(raw) {
                f64::NAN
            } else if scale_offset.is_none() {
                return TemporalSample::Integer(i128::from(raw));
            } else {
                raw as f64
            }
        }
        SampleType::Uint64 => {
            let raw = u64::from_ne_bytes(bytes.as_chunks::<8>().0[elem_idx]);
            let is_nd = match exact_int64_nodata {
                Some(crate::reader::ExactInt64NodataList::U64(list)) => list.contains(&raw),
                _ => nodata
                    .iter()
                    .any(|&nd| crate::reader::exact_u64_from_f64(nd) == Some(raw)),
            };
            if is_nd || valid_range.rejects_u64(raw) {
                f64::NAN
            } else if scale_offset.is_none() {
                return TemporalSample::Integer(i128::from(raw));
            } else {
                raw as f64
            }
        }
        SampleType::Float64 => check_f64(f64::from_ne_bytes(bytes.as_chunks::<8>().0[elem_idx])),
        SampleType::CInt16 => {
            let [re_b, im_b] = bytes.as_chunks::<2>().0.as_chunks::<2>().0[elem_idx];
            check_complex(f64::from(i16::from_ne_bytes(re_b)), f64::from(i16::from_ne_bytes(im_b)), true)
        }
        SampleType::CInt32 => {
            let [re_b, im_b] = bytes.as_chunks::<4>().0.as_chunks::<2>().0[elem_idx];
            check_complex(f64::from(i32::from_ne_bytes(re_b)), f64::from(i32::from_ne_bytes(im_b)), false)
        }
        SampleType::CFloat32 => {
            let [re_b, im_b] = bytes.as_chunks::<4>().0.as_chunks::<2>().0[elem_idx];
            check_complex(f64::from(f32::from_ne_bytes(re_b)), f64::from(f32::from_ne_bytes(im_b)), true)
        }
        SampleType::CFloat64 => {
            let [re_b, im_b] = bytes.as_chunks::<8>().0.as_chunks::<2>().0[elem_idx];
            check_complex(f64::from_ne_bytes(re_b), f64::from_ne_bytes(im_b), false)
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => f64::NAN,
    };
    if !raw.is_finite() {
        return TemporalSample::Float(f64::NAN);
    }
    TemporalSample::Float(match scale_offset {
        Some((scale, offset)) => raw * scale + offset,
        None => raw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sel::CfCalendar;

    fn reduce_pixel(op: TemporalOp, samples: &[(f64, f64)]) -> f64 {
        let mut acc = TileTemporalAccumulator::new(op, 1, 1, 1, 1);
        for (i, &(t, y)) in samples.iter().enumerate() {
            acc.update_pixel(0, y, t, i + 1 == samples.len());
        }
        let BandData::F64(vals) = acc.finalize().unwrap().data else { unreachable!() };
        vals[0]
    }

    #[test]
    fn large_offset_keeps_centered_moments_and_last_anomaly() {
        for (op, expected) in [
            (TemporalOp::TrendSlope, 2.),
            (TemporalOp::Std, 1.),
            (TemporalOp::Anomaly, 1.),
            (TemporalOp::Zscore, 1.),
        ] {
            assert_eq!(reduce_pixel(op, &[(0., f64::NAN), (0., 1e16), (1., 1e16 + 2.)]), expected);
        }
    }

    #[test]
    fn constant_harmonic_has_exact_zero_amplitude_and_phase() {
        let samples = [0., 90., 180., 270.].map(|day| (day / CfCalendar::Days360.days_per_year(), 10.));
        for op in [TemporalOp::HarmonicAmp, TemporalOp::HarmonicPhase] {
            assert_eq!(reduce_pixel(op, &samples), 0.);
        }
    }

    #[test]
    fn theil_sen_preserves_microsecond_pairs_and_large_even_medians() {
        let cf = CfTimeUnits {
            step_seconds: 1.,
            ref_days: 0,
            ref_sec_of_day: 0,
            ref_fraction: 0.,
            calendar: CfCalendar::NoLeap,
        };
        for (unit, expected) in [(TrendUnit::Day, 86_400_000_000.), (TrendUnit::Year, 31_536_000_000_000.)] {
            let slices = normalize_temporal_slices(&[(0, 0.), (1, 1e-6)], unit, Some(&cf)).unwrap();
            let slope = reduce_pixel(TemporalOp::TheilSen, &[(slices[0].t_val, 0.), (slices[1].t_val, 1.)]);
            assert!((slope / expected - 1.).abs() < 1e-15);
        }
        let samples = [0., 1., 2., 3.].map(|i| (i / 8., i * 2f64.powi(1020)));
        assert_eq!(reduce_pixel(TemporalOp::TheilSen, &samples), 2f64.powi(1023));
    }

    #[test]
    fn welford_recovers_exact_slope_and_anomaly_with_gaps_and_descending_time() {
        // Ascending vs descending order must give identical slope and use chronological max as `last`.
        let years = 3;
        let n_steps = years * 12;
        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            ref_fraction: 0.0,
            calendar: CfCalendar::Days360,
        };
        // Exact 30-day months on 360_day calendar -> t = 0, 30, 60, ..., slope = +0.25/yr!
        let mut raw_asc = Vec::new();
        for m in 0..n_steps {
            raw_asc.push((m, (m as f64) * 30.0));
        }
        let mut raw_desc = raw_asc.clone();
        raw_desc.reverse();
        // Flip slice indices in raw_desc so slice_idx=0 corresponds to newest date
        let desc_slices: Vec<(usize, f64)> = raw_desc
            .iter()
            .enumerate()
            .map(|(idx, &(_, t))| (idx, t))
            .collect();

        let norm_asc = normalize_temporal_slices(&raw_asc, TrendUnit::Year, Some(&cf)).unwrap();
        let norm_desc = normalize_temporal_slices(&desc_slices, TrendUnit::Year, Some(&cf)).unwrap();

        // Pixel 0: pure linear trend 10 + 0.25 * t_yr
        // Pixel 1: trend + orthogonal winter gaps (missing m % 12 == 0 or 1 or 11)
        // Pixel 2: zero variance [5.0; 36] -> zscore NaN, slope 0.0, std 0.0, anomaly 0.0
        // Pixel 3: single valid point -> trend_slope NaN, zscore NaN
        // Pixel 4: last step is NaN -> anomaly/zscore NaN, slope finite
        let run = |op, norm: &[TemporalSlice], flip: bool| -> Vec<f64> {
            let mut acc = TileWelford::new(op, 5, 1, 5, 1);
            for s in norm {
                let m = if flip { n_steps - 1 - s.slice_idx } else { s.slice_idx };
                let t_yr = (m as f64) / 12.0;
                let y0 = 10.0 + 0.25 * t_yr;
                let y1 = if matches!(m % 12, 0 | 1 | 11) {
                    f64::NAN
                } else {
                    20.0 + 0.25 * t_yr
                };
                let y2 = 5.0;
                let y3 = if m == 7 { 42.0 } else { f64::NAN };
                let y4 = if m == n_steps - 1 { f64::NAN } else { 1.0 + 0.5 * t_yr };
                for (px, y) in [y0, y1, y2, y3, y4].into_iter().enumerate() {
                    acc.update_pixel(px, y, s.t_val, s.is_last);
                }
            }
            let band = acc.finalize().unwrap();
            let BandData::F64(vals) = band.data else { unreachable!() };
            vals.to_vec()
        };

        let s_asc = run(TemporalOp::TrendSlope, &norm_asc, false);
        let s_desc = run(TemporalOp::TrendSlope, &norm_desc, true);
        for (px, exp) in [(0, 0.25), (1, 0.25), (2, 0.0), (4, 0.5)] {
            assert!((s_asc[px] - exp).abs() < 1e-12, "asc px {px}: {}", s_asc[px]);
            assert!((s_desc[px] - exp).abs() < 1e-12, "desc px {px}: {}", s_desc[px]);
        }
        assert!(s_asc[3].is_nan() && s_desc[3].is_nan());

        let z_asc = run(TemporalOp::Zscore, &norm_asc, false);
        let z_desc = run(TemporalOp::Zscore, &norm_desc, true);
        // On pure linear sequence of 36 evenly spaced points, last point zscore is sqrt(3)*((n-1)/(n+1))... exact match!
        assert!((z_asc[0] - z_desc[0]).abs() < 1e-12 && z_asc[0] > 1.5);
        assert!(z_asc[2].is_nan() && z_asc[3].is_nan() && z_asc[4].is_nan());
        assert!(z_desc[2].is_nan() && z_desc[3].is_nan() && z_desc[4].is_nan());

        let anom_asc = run(TemporalOp::Anomaly, &norm_asc, false);
        let anom_desc = run(TemporalOp::Anomaly, &norm_desc, true);
        assert!((anom_asc[0] - anom_desc[0]).abs() < 1e-12);
        assert_eq!(anom_asc[2], 0.0);
        assert!(anom_asc[4].is_nan() && anom_desc[4].is_nan());
    }

    #[test]
    fn harmonic_regression_recovers_amp_phase_and_anomaly_across_calendars() {
        for (cal, days_per_yr) in [
            (CfCalendar::Days360, 360.0),
            (CfCalendar::NoLeap, 365.0),
            (CfCalendar::ProlepticGregorian, 365.2425),
        ] {
            let cf = CfTimeUnits {
                step_seconds: 86400.0,
                ref_days: 0,
                ref_sec_of_day: 0,
                ref_fraction: 0.0,
                calendar: cal,
            };
            let n_steps = 36usize;
            let dt_days = days_per_yr / 12.0;
            let raw_slices: Vec<(usize, f64)> = (0..n_steps).map(|m| (m, (m as f64) * dt_days)).collect();

            for unit in [TrendUnit::Year, TrendUnit::Day] {
                let slices = normalize_temporal_slices(&raw_slices, unit, Some(&cf)).unwrap();
                let omega = harmonic_angular_freq(unit, Some(&cf)).unwrap();
                let params = TemporalParams {
                    harmonic_omega: Some(omega),
                    ..TemporalParams::default()
                };

                // Pixel 0: pure 15 + 4.5 * cos(wt - 1.1) (positive phi in [0, pi])
                // Pixel 1: 15 + 3.2 * cos(wt - (-2.3)) with winter NaN gaps (m % 12 in {0, 1, 11})
                // Pixel 2: 15 + 4.0 * cos(wt - 0.7) with last-step shock delta=5.0 (compared against exact 2-pass OLS)
                // Pixel 3: constant phase (only m % 12 == 0 valid) -> collinear |det| < 1e-12 -> NaN
                // Pixel 4: semi-annual only (m % 6 == 0) -> sin == 0 -> collinear -> NaN
                // Pixel 5: last step is NaN -> deseasonalized_anomaly NaN, amp/phase still valid!
                let run_op = |op| -> Vec<f64> {
                    let mut acc = TileTemporalAccumulator::new_with_params(op, &params, 6, 1, 6, 1);
                    for s in &slices {
                        let m = s.slice_idx;
                        let wt = omega * s.t_val;
                        let y0 = 15.0 + 4.5 * (wt - 1.1).cos();
                        let y1 = if matches!(m % 12, 1..=3) {
                            f64::NAN
                        } else {
                            15.0 + 3.2 * (wt - (-2.3)).cos()
                        };
                        let y2 = 15.0 + 4.0 * (wt - 0.7).cos() + if s.is_last { 5.0 } else { 0.0 };
                        let y3 = if m % 12 == 0 { 10.0 } else { f64::NAN };
                        let y4 = if m % 6 == 0 { 10.0 + (wt).cos() } else { f64::NAN };
                        let y5 = if s.is_last {
                            f64::NAN
                        } else {
                            15.0 + 2.5 * (wt - 0.4).cos()
                        };
                        for (px, y) in [y0, y1, y2, y3, y4, y5].into_iter().enumerate() {
                            acc.update_pixel(px, y, s.t_val, s.is_last);
                        }
                    }
                    let band = acc.finalize().unwrap();
                    let BandData::F64(vals) = band.data else { unreachable!() };
                    vals.to_vec()
                };

                let amp = run_op(TemporalOp::HarmonicAmp);
                let phase = run_op(TemporalOp::HarmonicPhase);
                let anom = run_op(TemporalOp::DeseasonalizedAnomaly);

                assert!((amp[0] - 4.5).abs() < 1e-11, "{cal:?} {unit:?} amp[0]={}", amp[0]);
                assert!((phase[0] - 1.1).abs() < 1e-11, "{cal:?} {unit:?} phase[0]={}", phase[0]);
                assert!(anom[0].abs() < 1e-11, "{cal:?} {unit:?} anom[0]={}", anom[0]);

                assert!((amp[1] - 3.2).abs() < 1e-11, "{cal:?} {unit:?} amp[1]={}", amp[1]);
                assert!((phase[1] - (-2.3)).abs() < 1e-11, "{cal:?} {unit:?} phase[1]={}", phase[1]);
                assert!(anom[1].abs() < 1e-11, "{cal:?} {unit:?} anom[1]={}", anom[1]);

                // Pixel 2: compare deseasonalized_anomaly against two-pass reference solve of exact model
                let mut pts2 = Vec::new();
                for s in &slices {
                    let wt = omega * s.t_val;
                    let y2 = 15.0 + 4.0 * (wt - 0.7).cos() + if s.is_last { 5.0 } else { 0.0 };
                    pts2.push((s.t_val, y2, s.is_last));
                }
                let mut sc = 0.0;
                let mut ss = 0.0;
                let mut scc = 0.0;
                let mut scs = 0.0;
                let mut sss = 0.0;
                let mut sy = 0.0;
                let mut scy = 0.0;
                let mut ssy = 0.0;
                for &(t, y, _) in &pts2 {
                    let (s, c) = (omega * t).sin_cos();
                    sc += c;
                    ss += s;
                    scc += c * c;
                    scs += c * s;
                    sss += s * s;
                    sy += y;
                    scy += c * y;
                    ssy += s * y;
                }
                let [c0, c1, s1] = solve_harmonic_3x3(HarmonicNormalSums {
                    n: pts2.len() as u32,
                    sum_c: sc,
                    sum_s: ss,
                    sum_cc: scc,
                    sum_cs: scs,
                    sum_ss: sss,
                    sum_y: sy,
                    sum_cy: scy,
                    sum_sy: ssy,
                })
                .unwrap();
                let (lt, ly, _) = pts2.iter().copied().find(|p| p.2).unwrap();
                let expected_anom2 = ly - (c0 + c1 * (omega * lt).cos() + s1 * (omega * lt).sin());
                assert!(
                    (anom[2] - expected_anom2).abs() < 1e-12 && anom[2] > 4.0,
                    "anom[2]={} vs {}",
                    anom[2],
                    expected_anom2
                );

                // Collinear pixels return NaN
                assert!(amp[3].is_nan() && phase[3].is_nan() && anom[3].is_nan());
                assert!(amp[4].is_nan() && phase[4].is_nan() && anom[4].is_nan());
                // Pixel 5: last_y is NaN -> deseasonalized_anomaly NaN, amp/phase finite
                assert!((amp[5] - 2.5).abs() < 1e-11);
                assert!((phase[5] - 0.4).abs() < 1e-11);
                assert!(anom[5].is_nan());
            }
        }

        // Sub-seasonal 3 6-hourly steps (collinear |det| < 1e-12) and missing CF time refusal
        assert!(harmonic_angular_freq(TrendUnit::Year, None).is_err());
        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            ref_fraction: 0.0,
            calendar: CfCalendar::NoLeap,
        };
        assert!(harmonic_angular_freq(TrendUnit::Step, Some(&cf)).is_err());
        let short_slices =
            normalize_temporal_slices(&[(0, 0.0), (1, 0.25), (2, 0.5)], TrendUnit::Year, Some(&cf))
                .unwrap();
        let params = TemporalParams {
            harmonic_omega: Some(harmonic_angular_freq(TrendUnit::Year, Some(&cf)).unwrap()),
            ..TemporalParams::default()
        };
        let mut acc =
            TileTemporalAccumulator::new_with_params(TemporalOp::HarmonicAmp, &params, 1, 1, 1, 1);
        for s in &short_slices {
            acc.update_pixel(0, 10.0 + (s.slice_idx as f64) * 0.1, s.t_val, s.is_last);
        }
        assert!(acc.finalize().is_none(), "3 6-hourly steps must fail conditioning -> NaN");
    }

    #[test]
    fn theil_sen_resists_outliers_and_enforces_slice_cap() {
        let mut params = TemporalParams::default();
        assert!(params.validate_for_op(TemporalOp::TheilSen, 256).is_ok());
        assert!(params.validate_for_op(TemporalOp::TheilSen, 257).is_err());

        // 20 steps: y = 5.0 + 0.5 * t, with 4 gross outliers (20%) corrupting OLS trend_slope.
        let mut acc_ts = TileTemporalAccumulator::new_with_params(
            TemporalOp::TheilSen,
            &params,
            3,
            1,
            3,
            1,
        );
        let mut acc_ols = TileTemporalAccumulator::new_with_params(
            TemporalOp::TrendSlope,
            &params,
            3,
            1,
            3,
            1,
        );
        for i in 0..20usize {
            let t = i as f64;
            let clean = 5.0 + 0.5 * t;
            // Pixel 0: 20% gross outliers (+500 at i in {2, 7, 13, 18})
            let y0 = if matches!(i, 2 | 7 | 13 | 18) {
                clean + 500.0 * if i > 10 { -1.0 } else { 1.0 }
            } else {
                clean
            };
            // Pixel 1: duplicate timestamps (all t = 3.0) -> no distinct pairs -> NaN
            let t1 = 3.0;
            // Pixel 2: only 1 valid point -> NaN
            let y2 = if i == 5 { 42.0 } else { f64::NAN };

            acc_ts.update_pixel(0, y0, t, i == 19);
            acc_ols.update_pixel(0, y0, t, i == 19);
            acc_ts.update_pixel(1, clean, t1, i == 19);
            acc_ts.update_pixel(2, y2, t, i == 19);
        }

        let BandData::F64(ts_vals) = acc_ts.finalize().unwrap().data else { unreachable!() };
        let BandData::F64(ols_vals) = acc_ols.finalize().unwrap().data else { unreachable!() };

        assert!((ts_vals[0] - 0.5).abs() < 1e-12, "theil_sen={}", ts_vals[0]);
        assert!((ols_vals[0] - 0.5).abs() > 1.0, "OLS should be corrupted: {}", ols_vals[0]);
        assert!(ts_vals[1].is_nan(), "duplicate timestamps must yield NaN");
        assert!(ts_vals[2].is_nan(), "single valid observation must yield NaN");

        // Threshold validation
        assert!(params.validate_for_op(TemporalOp::CountAbove, 10).is_err());
        params.threshold = Some(f64::NAN);
        assert!(params.validate_for_op(TemporalOp::DegreeDays, 10).is_err());
        params.threshold = Some(25.0);
        assert!(params.validate_for_op(TemporalOp::CountAbove, 10).is_ok());
    }

    #[test]
    fn threshold_reducers_match_bruteforce_and_preserve_nodata() {
        let params = TemporalParams {
            threshold: Some(25.0),
            ..TemporalParams::default()
        };
        let series = [20.0, 25.0, 26.0, 30.0, f64::NAN, 35.0, 24.5];
        for (op, expected) in [
            (TemporalOp::CountAbove, 3.0), // 26, 30, 35
            (TemporalOp::CountBelow, 2.0), // 20, 24.5
            (TemporalOp::DegreeDays, (26.0 - 25.0) + (30.0 - 25.0) + (35.0 - 25.0)), // 16.0
        ] {
            let mut acc = TileTemporalAccumulator::new_with_params(op, &params, 2, 1, 2, 1);
            for (i, &v) in series.iter().enumerate() {
                acc.update_pixel(0, v, i as f64, i == series.len() - 1);
                acc.update_pixel(1, f64::NAN, i as f64, i == series.len() - 1);
            }
            let BandData::F64(vals) = acc.finalize().unwrap().data else { unreachable!() };
            assert!((vals[0] - expected).abs() < 1e-12, "{op:?}: {} vs {expected}", vals[0]);
            assert!(vals[1].is_nan(), "{op:?}: all-NaN pixel must stay NaN");
        }
    }
}
