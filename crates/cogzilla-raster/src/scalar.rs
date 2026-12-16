//! Exact non-complex scalar representation for metadata, nodata sentinels, point readouts,
//! and zonal category keys (#3304).
//!
//! Unlike `f64`, [`ScalarValue`] preserves exact 64-bit signed and unsigned integers above
//! `2^53` (`9_007_199_254_740_992`) and 32-bit integers above `2^24` without silent narrowing.

use std::fmt;

use crate::SampleValue;

/// Exact real scalar value preserving `i64`, `u64`, and `f64` domains (#3304).
///
/// Complex samples intentionally do not convert into [`ScalarValue`] (use explicit
/// [`crate::ComplexMode`] projection first).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarValue {
    I64(i64),
    U64(u64),
    F64(f64),
}

impl ScalarValue {
    /// Convert a real [`SampleValue`] into an exact [`ScalarValue`].
    /// Returns `None` for complex variants so imaginary components are never silently dropped.
    #[inline]
    pub fn from_sample(sample: SampleValue) -> Option<Self> {
        match sample {
            SampleValue::U8(v) => Some(Self::U64(u64::from(v))),
            SampleValue::U16(v) => Some(Self::U64(u64::from(v))),
            SampleValue::U32(v) => Some(Self::U64(u64::from(v))),
            SampleValue::U64(v) => Some(Self::U64(v)),
            SampleValue::I8(v) => Some(Self::I64(i64::from(v))),
            SampleValue::I16(v) => Some(Self::I64(i64::from(v))),
            SampleValue::I32(v) => Some(Self::I64(i64::from(v))),
            SampleValue::I64(v) => Some(Self::I64(v)),
            SampleValue::F32(v) => Some(Self::F64(f64::from(v))),
            SampleValue::F64(v) => Some(Self::F64(v)),
            SampleValue::ComplexF32(_, _) | SampleValue::ComplexF64(_, _) => None,
        }
    }

    /// Convert to `f64` for floating-point computation (may round integers > `2^53`).
    #[inline]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::I64(v) => v as f64,
            Self::U64(v) => v as f64,
            Self::F64(v) => v,
        }
    }

    /// Whether this scalar is finite (all `I64`/`U64` values are finite).
    #[inline]
    pub const fn is_finite(self) -> bool {
        match self {
            Self::I64(_) | Self::U64(_) => true,
            Self::F64(v) => v.is_finite(),
        }
    }

    /// Exact mathematical equality across `I64`, `U64`, and `F64` without rounding integers > `2^53`.
    #[inline]
    pub fn exact_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::U64(b)) | (Self::U64(b), Self::I64(a)) => {
                a >= 0 && (a as u64) == b
            }
            (Self::F64(a), Self::F64(b)) => a == b,
            (Self::I64(i), Self::F64(f)) | (Self::F64(f), Self::I64(i)) => {
                crate::exact_i64_from_f64(f) == Some(i)
            }
            (Self::U64(u), Self::F64(f)) | (Self::F64(f), Self::U64(u)) => {
                crate::exact_u64_from_f64(f) == Some(u)
            }
        }
    }

    /// Exact nodata comparison, treating `NaN` as matching `NaN` and preserving 64-bit integer
    /// precision above `2^53`.
    #[inline]
    pub fn matches_nodata(self, nodata: Self) -> bool {
        match (self, nodata) {
            (Self::F64(a), Self::F64(b)) if a.is_nan() && b.is_nan() => true,
            _ => self.exact_eq(nodata),
        }
    }

    /// Exact `i64` representation if this scalar equals an `i64` without rounding.
    #[inline]
    pub fn exact_i64(self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(v),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::F64(v) => crate::exact_i64_from_f64(v),
        }
    }

    /// Exact `u64` representation if this scalar equals a `u64` without rounding.
    #[inline]
    pub fn exact_u64(self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::F64(v) => crate::exact_u64_from_f64(v),
        }
    }

    /// Canonical cache-key discriminator `(tag, bits)` distinguishing `I64`, `U64`, and `F64`
    /// so adjacent 64-bit integers above `2^53` never collide in caches, while equal integer
    /// values (e.g. `I64(5)` and `F64(5.0)`) canonicalize to the same key.
    #[inline]
    pub fn cache_key_bits(self) -> (u8, u64) {
        if let Some(v) = self.exact_i64() {
            (1, v as u64)
        } else if let Some(v) = self.exact_u64() {
            (2, v)
        } else {
            let f = self.as_f64();
            (
                3,
                if f.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    f.to_bits()
                },
            )
        }
    }

    /// Parse a nodata string (`"nan"`, `"inf"`, `"+inf"`, `"-inf"`, exact `i64`/`u64`, or finite `f64`).
    pub fn parse_nodata(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("nan") {
            return Ok(Self::F64(f64::NAN));
        }
        if trimmed.eq_ignore_ascii_case("inf") || trimmed.eq_ignore_ascii_case("+inf") {
            return Ok(Self::F64(f64::INFINITY));
        }
        if trimmed.eq_ignore_ascii_case("-inf") {
            return Ok(Self::F64(f64::NEG_INFINITY));
        }
        let int_tok = match trimmed.split_once('.') {
            Some((head, frac)) if !frac.is_empty() && frac.bytes().all(|b| b == b'0') => head,
            _ => trimmed,
        };
        if let Ok(v) = int_tok.parse::<i64>() {
            return Ok(Self::I64(v));
        }
        if let Ok(v) = int_tok.parse::<u64>() {
            return Ok(Self::U64(v));
        }
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|nd| nd.is_finite())
            .map(Self::F64)
            .ok_or_else(|| format!("invalid nodata value {raw:?}"))
    }
}

/// Canonical `f64` nodata string parser shared across HTTP, WASM, and bindings
/// (`"nan"`, `"inf"`, `"+inf"`, `"-inf"`, or numeric `f64`).
pub fn parse_nodata_value(raw: &str) -> Result<f64, String> {
    ScalarValue::parse_nodata(raw).map(ScalarValue::as_f64)
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::I64(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_value_preserves_64bit_integers_beyond_2_pow_53_3304() {
        let a = ScalarValue::I64((1_i64 << 53) + 1);
        let b = ScalarValue::I64((1_i64 << 53) + 2);
        assert!(!a.exact_eq(b));
        assert!(!a.matches_nodata(b));
        assert_eq!(a.to_string(), "9007199254740993");

        let u_max = ScalarValue::U64(u64::MAX);
        assert_eq!(u_max.to_string(), "18446744073709551615");
        assert!(!u_max.exact_eq(ScalarValue::F64(u64::MAX as f64)));

        // Cross-signed/unsigned exact match.
        assert!(ScalarValue::I64(42).exact_eq(ScalarValue::U64(42)));
        assert!(!ScalarValue::I64(-1).exact_eq(ScalarValue::U64(u64::MAX)));

        // NaN nodata matches NaN, never matches finite integer.
        assert!(ScalarValue::F64(f64::NAN).matches_nodata(ScalarValue::F64(f64::NAN)));
        assert!(!ScalarValue::I64(0).matches_nodata(ScalarValue::F64(f64::NAN)));

        // Complex samples must not silently coerce to real component.
        assert_eq!(
            ScalarValue::from_sample(SampleValue::ComplexF32(1.0, 2.0)),
            None
        );
        assert_eq!(
            ScalarValue::from_sample(SampleValue::I32(16_777_217)),
            Some(ScalarValue::I64(16_777_217))
        );
    }
}
