//! Shared temporal reduction vocabulary and WGSL wire-mode integers (`#729` / `#806`).

/// Temporal reduction operation applied across a selected 3-D cube slice range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TemporalOp {
    Mean,
    Std,
    Min,
    Max,
    TrendSlope,
    Anomaly,
    Zscore,
    HarmonicAmp,
    HarmonicPhase,
    DeseasonalizedAnomaly,
    TheilSen,
    CountAbove,
    CountBelow,
    DegreeDays,
}

impl TemporalOp {
    /// Parse a temporal reduction name, case-insensitive after trimming.
    pub fn from_str_opt(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().as_bytes();
        let mut buf = [0u8; 32];
        if trimmed.len() > buf.len() {
            return None;
        }
        for (dst, &src) in buf.iter_mut().zip(trimmed) {
            *dst = src.to_ascii_lowercase();
        }
        match std::str::from_utf8(&buf[..trimmed.len()]).ok()? {
            "mean" => Some(Self::Mean),
            "std" | "stdev" => Some(Self::Std),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "trend_slope" => Some(Self::TrendSlope),
            "anomaly" => Some(Self::Anomaly),
            "zscore" => Some(Self::Zscore),
            "harmonic_amp" => Some(Self::HarmonicAmp),
            "harmonic_phase" => Some(Self::HarmonicPhase),
            "deseasonalized_anomaly" => Some(Self::DeseasonalizedAnomaly),
            "theil_sen" => Some(Self::TheilSen),
            "count_above" => Some(Self::CountAbove),
            "count_below" => Some(Self::CountBelow),
            "degree_days" => Some(Self::DegreeDays),
            _ => None,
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
            Self::HarmonicAmp => "harmonic_amp",
            Self::HarmonicPhase => "harmonic_phase",
            Self::DeseasonalizedAnomaly => "deseasonalized_anomaly",
            Self::TheilSen => "theil_sen",
            Self::CountAbove => "count_above",
            Self::CountBelow => "count_below",
            Self::DegreeDays => "degree_days",
        }
    }

    pub const fn is_harmonic(self) -> bool {
        matches!(
            self,
            Self::HarmonicAmp | Self::HarmonicPhase | Self::DeseasonalizedAnomaly
        )
    }

    pub const fn requires_threshold(self) -> bool {
        matches!(self, Self::CountAbove | Self::CountBelow | Self::DegreeDays)
    }

    pub const fn requires_cf_time(self) -> bool {
        self.is_harmonic()
    }

    /// All [`TemporalOp`] variants in declaration order.
    pub const ALL: [Self; 14] = [
        Self::Mean,
        Self::Std,
        Self::Min,
        Self::Max,
        Self::TrendSlope,
        Self::Anomaly,
        Self::Zscore,
        Self::HarmonicAmp,
        Self::HarmonicPhase,
        Self::DeseasonalizedAnomaly,
        Self::TheilSen,
        Self::CountAbove,
        Self::CountBelow,
        Self::DegreeDays,
    ];

    /// True when this temporal reduction is supported by `temporal_welford.wgsl`.
    #[inline(always)]
    pub const fn supports_gpu(self) -> bool {
        self.gpu_mode().is_some()
    }

    /// WGSL wire-mode integer for `temporal_welford.wgsl` (`0..=6`), or `None` for
    /// CPU-only reductions.
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Mean => Some(0),
            Self::Std => Some(1),
            Self::Min => Some(2),
            Self::Max => Some(3),
            Self::TrendSlope => Some(4),
            Self::Anomaly => Some(5),
            Self::Zscore => Some(6),
            Self::HarmonicAmp
            | Self::HarmonicPhase
            | Self::DeseasonalizedAnomaly
            | Self::TheilSen
            | Self::CountAbove
            | Self::CountBelow
            | Self::DegreeDays => None,
        }
    }
}

impl std::fmt::Display for TemporalOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TemporalOp {
    type Err = crate::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            crate::ParseEnumError(format!(
                "unknown temporal op '{s}' (expected one of: mean, std, min, max, trend_slope, anomaly, zscore, harmonic_amp, harmonic_phase, deseasonalized_anomaly, theil_sen, count_above, count_below, degree_days)"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_gpu_agrees_with_gpu_mode_for_all_variants() {
        let mut gpu_count = 0usize;
        let mut cpu_only_count = 0usize;
        for op in TemporalOp::ALL {
            assert_eq!(op.supports_gpu(), op.gpu_mode().is_some(), "op={op:?}");
            if op.gpu_mode().is_some() {
                gpu_count += 1;
            } else {
                cpu_only_count += 1;
            }
        }
        assert_eq!(gpu_count, 7);
        assert_eq!(cpu_only_count, 7);
    }

    #[test]
    fn parsing_aliases_case_whitespace_and_overflow_length() {
        assert_eq!(TemporalOp::from_str_opt("  MEAN  "), Some(TemporalOp::Mean));
        assert_eq!(TemporalOp::from_str_opt("STDEV"), Some(TemporalOp::Std));
        assert_eq!(TemporalOp::from_str_opt("std"), Some(TemporalOp::Std));
        assert_eq!(
            TemporalOp::from_str_opt("Deseasonalized_Anomaly"),
            Some(TemporalOp::DeseasonalizedAnomaly)
        );
        assert_eq!(TemporalOp::from_str_opt(""), None);
        assert_eq!(TemporalOp::from_str_opt("   "), None);
        // Longer than the 32-byte stack buffer
        assert_eq!(TemporalOp::from_str_opt(&"a".repeat(33)), None);
        assert_eq!(TemporalOp::from_str_opt("median"), None);
    }

    #[test]
    fn classification_predicates_and_gpu_wire_codes() {
        let mut harmonic = Vec::new();
        let mut threshold = Vec::new();
        for op in TemporalOp::ALL {
            assert_eq!(op.requires_cf_time(), op.is_harmonic(), "op={op:?}");
            if op.is_harmonic() {
                harmonic.push(op);
            }
            if op.requires_threshold() {
                threshold.push(op);
            }
        }
        assert_eq!(
            harmonic,
            vec![
                TemporalOp::HarmonicAmp,
                TemporalOp::HarmonicPhase,
                TemporalOp::DeseasonalizedAnomaly,
            ]
        );
        assert_eq!(
            threshold,
            vec![
                TemporalOp::CountAbove,
                TemporalOp::CountBelow,
                TemporalOp::DegreeDays,
            ]
        );
        for (i, op) in TemporalOp::ALL.into_iter().take(7).enumerate() {
            assert_eq!(op.gpu_mode(), Some(i as u32));
        }
        for op in TemporalOp::ALL.into_iter().skip(7) {
            assert_eq!(op.gpu_mode(), None);
        }
    }
}
