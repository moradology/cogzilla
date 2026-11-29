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
        match raw.trim().to_ascii_lowercase().as_str() {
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

    /// True when this temporal reduction is supported by `temporal_welford.wgsl`.
    #[inline(always)]
    pub const fn supports_gpu(self) -> bool {
        matches!(
            self,
            Self::Mean
                | Self::Std
                | Self::Min
                | Self::Max
                | Self::TrendSlope
                | Self::Anomaly
                | Self::Zscore
        )
    }

    /// WGSL wire-mode integer for `temporal_welford.wgsl` (`0..=6`).
    #[inline(always)]
    pub const fn gpu_mode(self) -> u32 {
        match self {
            Self::Mean => 0,
            Self::Std => 1,
            Self::Min => 2,
            Self::Max => 3,
            Self::TrendSlope => 4,
            Self::Anomaly => 5,
            Self::Zscore => 6,
            _ => 0,
        }
    }
}
