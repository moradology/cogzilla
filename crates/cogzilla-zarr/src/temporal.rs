//! Streaming single-pass `f64` temporal reductions for 3-D and `?sel=`-pinned N-D Zarr cubes (#729, #797).
//!
//! Accumulates per-pixel state across chunk-ordered time slices in $O(W \times H)$ memory for
//! Welford moments/trends (`mean`, `std`, `min`, `max`, `trend_slope`, `anomaly`, `zscore`),
//! single-pass $3\times 3$ normal-equation harmonic regression (`harmonic_amp`, `harmonic_phase`,
//! `deseasonalized_anomaly`), threshold climate indices (`count_above`, `count_below`,
//! `degree_days`), and bounded non-parametric median pairwise slope (`theil_sen`, $T \le 256$).

use cogzilla_codec::{BandData, DecodedBand};

use crate::ZarrError;
use crate::reader::compute_stats_float;
use crate::sel::CfTimeUnits;
use crate::validity::{Complex, PackedValidity, Scalar};

pub use cogzilla_raster::TemporalOp;

/// Maximum number of time slices permitted for `TemporalOp::TheilSen` ($O(T^2)$ pairs/pixel).
pub const MAX_THEIL_SEN_SLICES: usize = 256;

/// Estimated working-memory bytes per grid pixel for [`TileTemporalAccumulator`] under `op`
/// across `num_slices` time steps (#3356).
///
/// Reflects the actual per-pixel accumulator storage so admission control does not undercount
/// `TheilSen` (which stores a `(t, v)` `f64` pair per valid sample per time step).
pub const fn temporal_accumulator_bytes_per_pixel(op: TemporalOp, num_slices: usize) -> usize {
    match op {
        TemporalOp::TheilSen => {
            // `n: u32` + `Vec<(f64, f64)>` header + geometric power-of-two capacity growth.
            let cap = if num_slices == 0 {
                0
            } else {
                let p = num_slices.next_power_of_two();
                if p < 4 { 4 } else { p }
            };
            std::mem::size_of::<u32>()
                .saturating_add(std::mem::size_of::<Vec<(f64, f64)>>())
                .saturating_add(cap.saturating_mul(std::mem::size_of::<(f64, f64)>()))
        }
        TemporalOp::DeseasonalizedAnomaly => 92,
        TemporalOp::HarmonicAmp | TemporalOp::HarmonicPhase => 64,
        TemporalOp::TrendSlope => 56,
        TemporalOp::Zscore => 36,
        TemporalOp::Mean | TemporalOp::Std | TemporalOp::Anomaly => 32,
        TemporalOp::Min
        | TemporalOp::Max
        | TemporalOp::CountAbove
        | TemporalOp::CountBelow
        | TemporalOp::DegreeDays => 16,
    }
}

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
        if op.is_harmonic()
            && !self
                .harmonic_omega
                .is_some_and(|w| w.is_finite() && w > 0.0)
        {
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
            t_val: if unit == TrendUnit::Step {
                i as f64
            } else {
                (t - sorted[0].1) * scale
            },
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

impl TileTemporalAccumulator {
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
            origin_y: if need_harmonic
                || need_trend
                || need_last_y
                || need_m2y
                || op == TemporalOp::Mean
            {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            mean_y: if need_mean_y {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            m2_y: if need_m2y { vec![0.0; len] } else { Vec::new() },
            mean_t: if need_trend {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            m2_t: if need_trend {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            c_ty: if need_trend {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            last_y: if need_last_y {
                vec![f64::NAN; len]
            } else {
                Vec::new()
            },
            last_t: if need_last_t {
                vec![f64::NAN; len]
            } else {
                Vec::new()
            },
            sum_c: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_s: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_cc: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_cs: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_ss: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_y: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_cy: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            sum_sy: if need_harmonic {
                vec![0.0; len]
            } else {
                Vec::new()
            },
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
        self.update_pixel_with_trig(
            idx,
            TemporalSample::Float(y),
            t_val,
            (sin_wt, cos_wt),
            is_last,
            1.0,
        );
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
        let Some((y, n)) = self.admit(idx, sample.as_f64(), t_val, is_last) else {
            return;
        };
        let previous_n = n - 1;
        match self.op {
            TemporalOp::Min => {
                if previous_n == 0 || y < self.mean_y[idx] {
                    self.mean_y[idx] = y;
                }
            }
            TemporalOp::Max => {
                if previous_n == 0 || y > self.mean_y[idx] {
                    self.mean_y[idx] = y;
                }
            }
            TemporalOp::Mean | TemporalOp::Std | TemporalOp::Anomaly | TemporalOp::Zscore => {
                let dy = y - self.mean_y[idx];
                self.mean_y[idx] += dy / f64::from(n);
                if !self.m2_y.is_empty() {
                    let dy2 = y - self.mean_y[idx];
                    self.m2_y[idx] += dy * dy2;
                }
            }
            TemporalOp::TrendSlope => {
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
                self.theil_sen_pts[idx].push((t_val, y));
            }
            TemporalOp::CountAbove => {
                let matches = match sample {
                    TemporalSample::Integer(raw) => raw > self.threshold.floor() as i128,
                    TemporalSample::Float(value) => value > self.threshold,
                };
                self.mean_y[idx] += f64::from(matches);
            }
            TemporalOp::CountBelow => {
                let matches = match sample {
                    TemporalSample::Integer(raw) => raw < self.threshold.ceil() as i128,
                    TemporalSample::Float(value) => value < self.threshold,
                };
                self.mean_y[idx] += f64::from(matches);
            }
            TemporalOp::DegreeDays => {
                if y > self.threshold {
                    self.mean_y[idx] += (y - self.threshold) * duration_days;
                }
            }
        }
    }

    #[inline(always)]
    fn admit(&mut self, idx: usize, mut y: f64, t_val: f64, is_last: bool) -> Option<(f64, u32)> {
        if !y.is_finite() {
            return None;
        }
        let previous_n = self.n[idx];
        let n = previous_n + 1;
        self.n[idx] = n;
        if !self.origin_y.is_empty() {
            if previous_n == 0 {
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
        Some((y, n))
    }

    #[cfg(test)]
    pub(crate) fn finalize(self) -> Option<DecodedBand> {
        let (tw, vw, vh) = (self.tw, self.vw, self.vh);
        band_from_plane(self.finalize_plane(), tw, vw, vh)
    }

    pub(crate) fn finalize_plane(self) -> Box<[f64]> {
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
        out
    }
}

pub(crate) fn band_from_plane(
    out: Box<[f64]>,
    tw: usize,
    vw: usize,
    vh: usize,
) -> Option<DecodedBand> {
    let stats = compute_stats_float(&out, tw, vw, vh);
    (!stats.all_nodata).then_some(DecodedBand {
        data: BandData::F64(out),
        width: vw as u32,
        height: vh as u32,
        stats,
    })
}

pub(crate) struct RowCtx {
    pub t_val: f64,
    pub trig: (f64, f64),
    pub is_last: bool,
    pub duration_days: f64,
}

pub(crate) type FoldRowFn = fn(&mut TileTemporalAccumulator, usize, &[f64], &RowCtx);

pub(crate) fn fold_row_fn(op: TemporalOp) -> FoldRowFn {
    use TemporalOp::*;
    match op {
        Min => extreme::<false>,
        Max => extreme::<true>,
        Mean | Anomaly => welford::<false>,
        Std | Zscore => welford::<true>,
        TrendSlope => trend,
        HarmonicAmp | HarmonicPhase | DeseasonalizedAnomaly => harmonic,
        TheilSen => theil_sen,
        CountAbove => count::<true>,
        CountBelow => count::<false>,
        DegreeDays => degree_days,
    }
}

#[inline(always)]
fn fold_valid(
    acc: &mut TileTemporalAccumulator,
    base: usize,
    ys: &[f64],
    ctx: &RowCtx,
    mut update: impl FnMut(&mut TileTemporalAccumulator, usize, f64, u32),
) {
    for (col, &y) in ys.iter().enumerate() {
        let i = base + col;
        if let Some((y, n)) = acc.admit(i, y, ctx.t_val, ctx.is_last) {
            update(acc, i, y, n);
        }
    }
}

fn extreme<const MAX: bool>(
    acc: &mut TileTemporalAccumulator,
    base: usize,
    ys: &[f64],
    ctx: &RowCtx,
) {
    fold_valid(acc, base, ys, ctx, |a, i, y, n| {
        if n == 1
            || if MAX {
                y > a.mean_y[i]
            } else {
                y < a.mean_y[i]
            }
        {
            a.mean_y[i] = y;
        }
    });
}

fn welford<const M2: bool>(
    acc: &mut TileTemporalAccumulator,
    base: usize,
    ys: &[f64],
    ctx: &RowCtx,
) {
    fold_valid(acc, base, ys, ctx, |a, i, y, n| {
        let dy = y - a.mean_y[i];
        a.mean_y[i] += dy / f64::from(n);
        if M2 {
            a.m2_y[i] += dy * (y - a.mean_y[i]);
        }
    });
}

fn trend(acc: &mut TileTemporalAccumulator, base: usize, ys: &[f64], ctx: &RowCtx) {
    fold_valid(acc, base, ys, ctx, |a, i, y, n| {
        let dt = ctx.t_val - a.mean_t[i];
        let dy = y - a.mean_y[i];
        a.mean_t[i] += dt / f64::from(n);
        a.mean_y[i] += dy / f64::from(n);
        a.m2_t[i] += dt * (ctx.t_val - a.mean_t[i]);
        a.c_ty[i] += dt * (y - a.mean_y[i]);
    });
}

fn harmonic(acc: &mut TileTemporalAccumulator, base: usize, ys: &[f64], ctx: &RowCtx) {
    let (sin, cos) = ctx.trig;
    fold_valid(acc, base, ys, ctx, |a, i, y, _| {
        a.sum_c[i] += cos;
        a.sum_s[i] += sin;
        a.sum_cc[i] += cos * cos;
        a.sum_cs[i] += cos * sin;
        a.sum_ss[i] += sin * sin;
        a.sum_y[i] += y;
        a.sum_cy[i] += cos * y;
        a.sum_sy[i] += sin * y;
    });
}

fn theil_sen(acc: &mut TileTemporalAccumulator, base: usize, ys: &[f64], ctx: &RowCtx) {
    fold_valid(acc, base, ys, ctx, |a, i, y, _| {
        a.theil_sen_pts[i].push((ctx.t_val, y))
    });
}

fn count<const ABOVE: bool>(
    acc: &mut TileTemporalAccumulator,
    base: usize,
    ys: &[f64],
    ctx: &RowCtx,
) {
    fold_valid(acc, base, ys, ctx, |a, i, y, _| {
        a.mean_y[i] += f64::from(if ABOVE {
            y > a.threshold
        } else {
            y < a.threshold
        });
    });
}

fn degree_days(acc: &mut TileTemporalAccumulator, base: usize, ys: &[f64], ctx: &RowCtx) {
    fold_valid(acc, base, ys, ctx, |a, i, y, _| {
        if y > a.threshold {
            a.mean_y[i] += (y - a.threshold) * ctx.duration_days;
        }
    });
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

fn real<T: Copy + PartialOrd + Into<f64>>(rule: &Scalar<T>, v: T) -> TemporalSample {
    TemporalSample::Float(if rule.accepts(v) { v.into() } else { f64::NAN })
}
fn wide<T: Copy + PartialOrd + Into<i128>>(rule: &Scalar<T>, v: T) -> TemporalSample {
    if rule.accepts(v) {
        TemporalSample::Integer(v.into())
    } else {
        TemporalSample::Float(f64::NAN)
    }
}
fn complex<T: Copy + PartialEq + Into<f64>>(rule: &Complex<T>, re: T, im: T) -> TemporalSample {
    TemporalSample::Float(if rule.accepts((re, im)) {
        re.into().hypot(im.into())
    } else {
        f64::NAN
    })
}

macro_rules! sample {
    ($bytes:ident, $elem_idx:ident, $ty:ty) => {
        <$ty>::from_ne_bytes($bytes.as_chunks().0[$elem_idx])
    };
}
macro_rules! pair {
    ($bytes:ident, $elem_idx:ident, $rule:expr, $ty:ty) => {{
        let [re, im] = $bytes.as_chunks().0.as_chunks::<2>().0[$elem_idx];
        complex(
            $rule,
            <$ty>::from_ne_bytes(re).into(),
            <$ty>::from_ne_bytes(im).into(),
        )
    }};
}

pub(crate) type DecodeRowFn = fn(&PackedValidity, &[u8], usize, usize, &mut [f64]);

// Define conversions once for both the scalar path and the strided row decoders.
// Only the row entry point destructures the validity rule.
macro_rules! temporal_decoders {
    (|$rule:ident, $bytes:ident, $elem_idx:ident| $($variant:ident => $convert:expr),+ $(,)?) => {
        pub(crate) fn decode_row_fn(validity: &PackedValidity) -> DecodeRowFn {
            match validity {
                $(PackedValidity::$variant(_) => {
                    #[inline(never)]
                    fn decode_row(
                        validity: &PackedValidity,
                        $bytes: &[u8],
                        start: usize,
                        stride: usize,
                        out: &mut [f64],
                    ) {
                        let PackedValidity::$variant($rule) = validity else { unreachable!() };
                        for (col, dst) in out.iter_mut().enumerate() {
                            let $elem_idx = start + col * stride;
                            *dst = ($convert).as_f64();
                        }
                    }
                    decode_row
                }),+
            }
        }

        #[inline]
        fn raw_sample($bytes: &[u8], $elem_idx: usize, validity: &PackedValidity) -> TemporalSample {
            match validity {
                $(PackedValidity::$variant($rule) => $convert),+
            }
        }
    }
}

temporal_decoders! {
    |rule, bytes, elem_idx|
    U8 => real(rule, bytes[elem_idx]),
    I8 => real(rule, sample!(bytes, elem_idx, i8)),
    U16 => real(rule, sample!(bytes, elem_idx, u16)),
    I16 => real(rule, sample!(bytes, elem_idx, i16)),
    U32 => real(rule, sample!(bytes, elem_idx, u32)),
    I32 => real(rule, sample!(bytes, elem_idx, i32)),
    U64 => wide(rule, sample!(bytes, elem_idx, u64)),
    I64 => wide(rule, sample!(bytes, elem_idx, i64)),
    F16 => real(rule, half::f16::from_bits(sample!(bytes, elem_idx, u16)).to_f32()),
    F32 => real(rule, sample!(bytes, elem_idx, f32)),
    F64 => real(rule, sample!(bytes, elem_idx, f64)),
    CInt16 => pair!(bytes, elem_idx, rule, i16),
    CInt32 => pair!(bytes, elem_idx, rule, i32),
    CFloat32 => pair!(bytes, elem_idx, rule, f32),
    CFloat64 => pair!(bytes, elem_idx, rule, f64),
}

/// Decode one native-endian sample, applying CF missingness before magnitude or scaling.
#[inline]
pub(crate) fn decode_temporal_sample(
    bytes: &[u8],
    elem_idx: usize,
    validity: &PackedValidity,
    scale_offset: Option<(f64, f64)>,
) -> TemporalSample {
    let raw = raw_sample(bytes, elem_idx, validity);
    match scale_offset {
        Some((scale, offset)) => TemporalSample::Float(raw.as_f64() * scale + offset),
        None => raw,
    }
}

#[cfg(test)]
mod tests;
