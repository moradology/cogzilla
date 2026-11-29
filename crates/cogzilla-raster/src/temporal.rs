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
}

impl TemporalOp {
    /// Parse a temporal reduction name (`"mean"`, `"std"`/`"stdev"`, `"min"`, `"max"`,
    /// `"trend_slope"`, `"anomaly"`, `"zscore"`), case-insensitive after trimming.
    pub fn from_str_opt(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mean" => Some(Self::Mean),
            "std" | "stdev" => Some(Self::Std),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "trend_slope" => Some(Self::TrendSlope),
            "anomaly" => Some(Self::Anomaly),
            "zscore" => Some(Self::Zscore),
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
        }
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
        }
    }
}
