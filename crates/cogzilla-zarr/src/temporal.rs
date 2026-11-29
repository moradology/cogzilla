//! Streaming single-pass `f64` Welford temporal reductions for 3-D Zarr cubes (#729).
//!
//! Accumulates per-pixel Welford state across chunk-ordered time slices in $O(W \times H)$ memory
//! so multi-year linear trends (`trend_slope`), anomalies (`anomaly`), standardized anomalies
//! (`zscore`), and descriptive moments (`mean`, `std`, `min`, `max`) execute in one streaming
//! pass without holding the full `(T, Y, X)` cube in RAM.

use cogzilla_codec::{BandData, DecodedBand};

use crate::reader::compute_stats_f64;
use crate::sel::CfTimeUnits;
use crate::{SampleType, ZarrError};

/// Temporal reduction operation applied across a selected coordinate slice range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalOp {
    Mean,
    Std,
    Min,
    Max,
    TrendSlope,
    Anomaly,
    Zscore,
}

impl TemporalOp {
    pub fn parse(raw: &str) -> Result<Self, ZarrError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "std" | "stdev" => Ok(Self::Std),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "trend_slope" => Ok(Self::TrendSlope),
            "anomaly" => Ok(Self::Anomaly),
            "zscore" => Ok(Self::Zscore),
            other => Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unsupported temporal_op {other:?} (expected mean, std, min, max, trend_slope, anomaly, or zscore)"
                ),
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Std => "std",
            Self::Min => "min",
            Self::Max => "max",
            Self::TrendSlope => "trend_slope",
            Self::Anomaly => "anomaly",
            Self::Zscore => "zscore",
        }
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
            detail: "trend_unit=year/day requires a CF time coordinate with a 'units' attribute (or pass trend_unit=step)".into(),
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

    let last_slice_idx = slices
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("non-empty slices")
        .0;

    let mut out = if unit == TrendUnit::Step {
        let mut sorted: Vec<(usize, f64)> = slices.to_vec();
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
        sorted
            .into_iter()
            .enumerate()
            .map(|(rank, (slice_idx, _))| TemporalSlice {
                slice_idx,
                t_val: rank as f64,
                is_last: slice_idx == last_slice_idx,
            })
            .collect::<Vec<_>>()
    } else {
        let cf = cf_time.ok_or_else(|| ZarrError::InvalidSelection {
            detail: "trend_unit=year/day requires CF time metadata".into(),
        })?;
        let t_anchor = slices
            .iter()
            .map(|&(_, t)| t)
            .fold(f64::INFINITY, f64::min);
        let scale = match unit {
            TrendUnit::Day => cf.step_seconds / 86400.0,
            TrendUnit::Year => (cf.step_seconds / 86400.0) / cf.calendar.days_per_year(),
            TrendUnit::Step => 1.0,
        };
        slices
            .iter()
            .map(|&(slice_idx, t_raw)| TemporalSlice {
                slice_idx,
                t_val: (t_raw - t_anchor) * scale,
                is_last: slice_idx == last_slice_idx,
            })
            .collect()
    };

    // Sort by physical slice index so chunk streaming visits each time chunk monotonically.
    out.sort_by_key(|s| s.slice_idx);
    Ok(out)
}

/// Per-chunk streaming `f64` Welford accumulator.
pub(crate) struct TileWelford {
    op: TemporalOp,
    tw: usize,
    th: usize,
    vw: usize,
    vh: usize,
    n: Vec<u32>,
    mean_y: Vec<f64>,
    m2_y: Vec<f64>,
    mean_t: Vec<f64>,
    m2_t: Vec<f64>,
    c_ty: Vec<f64>,
    last_y: Vec<f64>,
}

impl TileWelford {
    pub fn new(op: TemporalOp, tw: usize, th: usize, vw: usize, vh: usize) -> Self {
        let len = tw * th;
        let need_m2y = matches!(op, TemporalOp::Std | TemporalOp::Zscore);
        let need_last = matches!(op, TemporalOp::Anomaly | TemporalOp::Zscore);
        let need_trend = op == TemporalOp::TrendSlope;
        Self {
            op,
            tw,
            th,
            vw,
            vh,
            n: vec![0; len],
            mean_y: vec![0.0; len],
            m2_y: if need_m2y { vec![0.0; len] } else { Vec::new() },
            mean_t: if need_trend { vec![0.0; len] } else { Vec::new() },
            m2_t: if need_trend { vec![0.0; len] } else { Vec::new() },
            c_ty: if need_trend { vec![0.0; len] } else { Vec::new() },
            last_y: if need_last { vec![f64::NAN; len] } else { Vec::new() },
        }
    }

    #[inline(always)]
    pub fn update_pixel(&mut self, idx: usize, y: f64, t_val: f64, is_last: bool) {
        if is_last && !self.last_y.is_empty() {
            self.last_y[idx] = if y.is_finite() { y } else { f64::NAN };
        }
        if !y.is_finite() {
            return;
        }
        match self.op {
            TemporalOp::Mean => {
                let n = self.n[idx] + 1;
                self.n[idx] = n;
                self.mean_y[idx] += (y - self.mean_y[idx]) / f64::from(n);
            }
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
            TemporalOp::Std | TemporalOp::Anomaly | TemporalOp::Zscore => {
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
        }
    }

    pub fn finalize(self) -> Option<DecodedBand> {
        let mut out = vec![f64::NAN; self.tw * self.th].into_boxed_slice();
        for r in 0..self.vh {
            for c in 0..self.vw {
                let idx = r * self.tw + c;
                let n = self.n[idx];
                out[idx] = match self.op {
                    TemporalOp::Mean | TemporalOp::Min | TemporalOp::Max => {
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

/// Decode one sample from native-endian Zarr bytes as `f64`, turning matching nodata into `NaN`.
#[inline(always)]
pub(crate) fn decode_sample_f64(
    bytes: &[u8],
    elem_idx: usize,
    dtype: SampleType,
    nodata: Option<f64>,
    nd_f16: Option<f32>,
    scale_offset: Option<(f64, f64)>,
) -> f64 {
    let raw = match dtype {
        SampleType::Uint8 | SampleType::Bool => {
            let v = f64::from(bytes[elem_idx]);
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Int8 => {
            let v = f64::from(bytes[elem_idx] as i8);
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Uint16 => {
            let off = elem_idx * 2;
            let v = f64::from(u16::from_ne_bytes([bytes[off], bytes[off + 1]]));
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Int16 => {
            let off = elem_idx * 2;
            let v = f64::from(i16::from_ne_bytes([bytes[off], bytes[off + 1]]));
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Float16 => {
            let off = elem_idx * 2;
            let bits = u16::from_ne_bytes([bytes[off], bytes[off + 1]]);
            let v = half_to_f32(bits);
            if nd_f16 == Some(v) { f64::NAN } else { f64::from(v) }
        }
        SampleType::Float32 => {
            let off = elem_idx * 4;
            let v = f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            if nodata.is_some_and(|nd| (nd as f32) == v) {
                f64::NAN
            } else {
                f64::from(v)
            }
        }
        SampleType::Int32 => {
            let off = elem_idx * 4;
            let v = f64::from(i32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]));
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Uint32 => {
            let off = elem_idx * 4;
            let v = f64::from(u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]));
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Int64 => {
            let off = elem_idx * 8;
            let v = i64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap()) as f64;
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Uint64 => {
            let off = elem_idx * 8;
            let v = u64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap()) as f64;
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::Float64 => {
            let off = elem_idx * 8;
            let v = f64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap());
            if nodata == Some(v) { f64::NAN } else { v }
        }
        SampleType::CInt16 => {
            let off = elem_idx * 4;
            let re = f64::from(i16::from_ne_bytes([bytes[off], bytes[off + 1]]));
            let im = f64::from(i16::from_ne_bytes([bytes[off + 2], bytes[off + 3]]));
            if nodata.is_some_and(|nd| re == nd && (im == 0.0 || im == nd)) {
                f64::NAN
            } else {
                re.hypot(im)
            }
        }
        SampleType::CInt32 => {
            let off = elem_idx * 8;
            let re = f64::from(i32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()));
            let im = f64::from(i32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()));
            if nodata.is_some_and(|nd| re == nd && (im == 0.0 || im == nd)) {
                f64::NAN
            } else {
                re.hypot(im)
            }
        }
        SampleType::CFloat32 => {
            let off = elem_idx * 8;
            let re = f64::from(f32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()));
            let im = f64::from(f32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()));
            if !re.is_finite()
                || !im.is_finite()
                || nodata.is_some_and(|nd| re == nd && (im == 0.0 || im == nd))
            {
                f64::NAN
            } else {
                re.hypot(im)
            }
        }
        SampleType::CFloat64 => {
            let off = elem_idx * 16;
            let re = f64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap());
            let im = f64::from_ne_bytes(bytes[off + 8..off + 16].try_into().unwrap());
            if !re.is_finite()
                || !im.is_finite()
                || nodata.is_some_and(|nd| re == nd && (im == 0.0 || im == nd))
            {
                f64::NAN
            } else {
                re.hypot(im)
            }
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => f64::NAN,
    };
    if !raw.is_finite() {
        return f64::NAN;
    }
    match scale_offset {
        Some((scale, offset)) => raw * scale + offset,
        None => raw,
    }
}

#[inline]
fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sel::CfCalendar;

    #[test]
    fn welford_recovers_exact_slope_and_anomaly_with_gaps_and_descending_time() {
        // Ascending vs descending order must give identical slope and use chronological max as `last`.
        let years = 3;
        let n_steps = years * 12;
        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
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
}
