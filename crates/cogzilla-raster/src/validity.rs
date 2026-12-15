//! Borrowed raster validity and opacity. Numeric eligibility is a separate choice:
//! a valid floating-point sample can still be unsuitable for an operation.

/// A packed mask with pixel zero in the least significant bit of byte zero.
/// Padding bits and out-of-bounds pixels are never valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitMaskRef<'a> {
    bytes: &'a [u8],
    len: usize,
}

impl<'a> BitMaskRef<'a> {
    /// Borrow only the bytes needed for `len` pixels. Reject a short buffer.
    pub fn new(bytes: &'a [u8], len: usize) -> Option<Self> {
        Some(Self {
            bytes: bytes.get(..len.div_ceil(8))?,
            len,
        })
    }

    pub const fn len(self) -> usize {
        self.len
    }
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
    pub const fn as_bytes(self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub fn is_valid(self, idx: usize) -> bool {
        idx < self.len && self.bytes[idx / 8] & (1 << (idx % 8)) != 0
    }
}

/// Reduce sample validity to pixel validity. Band indices are zero-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BandValidityRule {
    Any,
    All,
    Selected(usize),
}

impl BandValidityRule {
    /// Short-circuit over a set of bands. Empty sets and missing selections fail.
    #[inline]
    pub fn evaluate(self, bands: usize, mut valid: impl FnMut(usize) -> bool) -> bool {
        match self {
            Self::Any => (0..bands).any(valid),
            Self::All => bands != 0 && (0..bands).all(valid),
            Self::Selected(b) => b < bands && valid(b),
        }
    }
}

/// Band-major, byte-aligned planes of LSB-first packed pixel masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandMasksRef<'a> {
    bytes: &'a [u8],
    band_count: usize,
    pixel_count: usize,
    band_stride_bytes: usize,
}

impl<'a> BandMasksRef<'a> {
    pub fn new(bytes: &'a [u8], band_count: usize, pixel_count: usize) -> Option<Self> {
        Self::with_stride(bytes, band_count, pixel_count, pixel_count.div_ceil(8))
    }

    /// Allow padding between planes. No trailing padding is required.
    pub fn with_stride(
        bytes: &'a [u8],
        band_count: usize,
        pixel_count: usize,
        band_stride_bytes: usize,
    ) -> Option<Self> {
        let width = pixel_count.div_ceil(8);
        if band_stride_bytes < width {
            return None;
        }
        let len = if band_count == 0 {
            0
        } else {
            (band_count - 1)
                .checked_mul(band_stride_bytes)?
                .checked_add(width)?
        };
        Some(Self {
            bytes: bytes.get(..len)?,
            band_count,
            pixel_count,
            band_stride_bytes,
        })
    }

    pub const fn band_count(self) -> usize {
        self.band_count
    }
    pub const fn pixel_count(self) -> usize {
        self.pixel_count
    }

    pub fn band(self, band: usize) -> Option<BitMaskRef<'a>> {
        if band >= self.band_count {
            return None;
        }
        BitMaskRef::new(
            &self.bytes[band * self.band_stride_bytes..],
            self.pixel_count,
        )
    }

    #[inline]
    pub fn is_sample_valid(self, band: usize, idx: usize) -> bool {
        band < self.band_count
            && idx < self.pixel_count
            && self.bytes[band * self.band_stride_bytes + idx / 8] & (1 << (idx % 8)) != 0
    }

    #[inline]
    pub fn is_pixel_valid(self, idx: usize, rule: BandValidityRule) -> bool {
        rule.evaluate(self.band_count, |band| self.is_sample_valid(band, idx))
    }
}

/// Uniform and shared masks apply to every band. Only per-band masks carry a band count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Validity<'a> {
    AllValid,
    AllInvalid,
    Bits(BitMaskRef<'a>),
    PerBand(BandMasksRef<'a>),
}

impl Validity<'_> {
    #[inline]
    pub fn is_sample_valid(self, band: usize, idx: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllInvalid => false,
            Self::Bits(bits) => bits.is_valid(idx),
            Self::PerBand(masks) => masks.is_sample_valid(band, idx),
        }
    }

    #[inline]
    pub fn is_pixel_valid(self, idx: usize, rule: BandValidityRule) -> bool {
        match self {
            Self::PerBand(masks) => masks.is_pixel_valid(idx, rule),
            _ => self.is_sample_valid(0, idx),
        }
    }

    /// Constant-time representation check, without scanning mask bytes.
    pub const fn is_all_valid(self) -> bool {
        matches!(self, Self::AllValid)
    }
    /// Constant-time representation check, without scanning mask bytes.
    pub const fn is_all_invalid(self) -> bool {
        matches!(self, Self::AllInvalid)
    }
}

/// Pixel alpha in the raster pipeline's 0..=255 units. Missing entries are transparent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Opacity<'a> {
    Opaque,
    U8(&'a [u8]),
    F32(&'a [f32]),
}

impl Opacity<'_> {
    /// Constant-time representation check.
    pub const fn is_opaque(self) -> bool {
        matches!(self, Self::Opaque)
    }

    #[inline]
    pub fn is_positive(self, idx: usize) -> bool {
        match self {
            Self::Opaque => true,
            Self::U8(a) => a.get(idx).is_some_and(|&v| v > 0),
            Self::F32(a) => a.get(idx).is_some_and(|&m| m.is_finite() && m > 0.0),
        }
    }

    /// Preserve the original floating-point value, including fractional alpha.
    #[inline]
    pub fn as_f32(self, idx: usize) -> f32 {
        match self {
            Self::Opaque => 255.0,
            Self::U8(a) => a.get(idx).copied().map_or(0.0, f32::from),
            Self::F32(a) => a.get(idx).copied().unwrap_or(0.0),
        }
    }
}

/// A pixel contributes only when its alpha is positive and its validity rule passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleValidity<'a> {
    pub valid: Validity<'a>,
    pub opacity: Opacity<'a>,
}

impl SampleValidity<'_> {
    pub const ALL_VALID: Self = Self {
        valid: Validity::AllValid,
        opacity: Opacity::Opaque,
    };
    pub const fn all_valid() -> Self {
        Self::ALL_VALID
    }

    #[inline]
    pub fn is_sample_valid(self, band: usize, idx: usize) -> bool {
        self.opacity.is_positive(idx) && self.valid.is_sample_valid(band, idx)
    }

    #[inline]
    pub fn is_pixel_valid(self, idx: usize, rule: BandValidityRule) -> bool {
        self.opacity.is_positive(idx) && self.valid.is_pixel_valid(idx, rule)
    }
}

/// Whether infinities are eligible for a numeric operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericEligibility {
    NonNan,
    Finite,
}

impl NumericEligibility {
    #[inline]
    pub fn is_eligible_f32(self, v: f32) -> bool {
        match self {
            Self::NonNan => !v.is_nan(),
            Self::Finite => v.is_finite(),
        }
    }

    #[inline]
    pub fn is_eligible_f64(self, v: f64) -> bool {
        match self {
            Self::NonNan => !v.is_nan(),
            Self::Finite => v.is_finite(),
        }
    }
}

/// Value used for absent storage, e.g. a missing Zarr chunk. It may be valid data.
///
/// ```compile_fail
/// use cogzilla_raster::{StorageFill, NodataSentinel};
/// let _: NodataSentinel<u8> = StorageFill(0u8).into();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageFill<T>(pub T);

impl<T> StorageFill<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
    pub const fn value(&self) -> &T {
        &self.0
    }
}

/// A value explicitly declared to denote a missing sample.
///
/// ```compile_fail
/// use cogzilla_raster::{StorageFill, NodataSentinel};
/// let _: StorageFill<u8> = NodataSentinel(0u8).into();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodataSentinel<T>(pub T);

impl<T> NodataSentinel<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
    pub const fn value(&self) -> &T {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BandValidityRule::*;

    #[test]
    fn packed_edges_and_bounds() {
        let bytes = [0x81, 0xff, 1];
        let bits = BitMaskRef::new(&bytes, 9).unwrap();
        assert_eq!(bits.as_bytes(), &bytes[..2]);
        assert_eq!(bits.len(), 9);
        assert!(!bits.is_empty());
        let shared = Validity::Bits(bits);
        for i in 0..17 {
            assert_eq!(shared.is_sample_valid(3, i), matches!(i, 0 | 7 | 8));
            assert_eq!(shared.is_pixel_valid(i, All), bits.is_valid(i));
        }
        assert!(!bits.is_valid(usize::MAX));
        assert!(BitMaskRef::new(&[], 0).unwrap().is_empty());
        assert!(BitMaskRef::new(&bytes, usize::MAX).is_none());
        assert!(BitMaskRef::new(&bytes[..1], 9).is_none());
    }

    #[test]
    fn strided_masks_and_reductions() {
        let masks = BandMasksRef::with_stride(&[3, 1, 0xff, 5, 0], 2, 9, 3).unwrap();
        assert_eq!((masks.band_count(), masks.pixel_count()), (2, 9));
        assert_eq!(masks.band(1).unwrap().as_bytes(), &[5, 0]);
        assert!(masks.band(2).is_none());
        let v = Validity::PerBand(masks);
        assert!(v.is_pixel_valid(0, All));
        assert!(!v.is_pixel_valid(1, All));
        assert!(v.is_pixel_valid(2, Any));
        assert!(!v.is_pixel_valid(3, Any));
        assert!(v.is_pixel_valid(8, Selected(0)));
        assert!(!v.is_pixel_valid(8, Selected(1)));
        assert!(!v.is_pixel_valid(0, Selected(2)));
        assert!(!v.is_sample_valid(2, 0));
        assert!(!v.is_sample_valid(0, 9));
        assert!(!BandMasksRef::new(&[], 0, 1).unwrap().is_pixel_valid(0, All));
        assert!(BandMasksRef::new(&[1], 2, 1).is_none());
        assert!(BandMasksRef::with_stride(&[0; 4], 2, 9, 1).is_none());
        assert!(BandMasksRef::with_stride(&[], 2, 8, usize::MAX).is_none());
    }

    #[test]
    fn uniform_masks_and_opacity() {
        let all = SampleValidity::all_valid();
        assert_eq!(all, SampleValidity::ALL_VALID);
        assert!(all.valid.is_all_valid() && all.opacity.is_opaque());
        assert!(all.is_sample_valid(1, usize::MAX));
        assert_eq!(all.opacity.as_f32(0), 255.0);
        let none = Validity::AllInvalid;
        assert!(none.is_all_invalid() && !none.is_all_valid());
        assert!(!none.is_pixel_valid(0, Any));
        let alpha = Opacity::F32(&[0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25]);
        for i in 0..7 {
            assert_eq!(alpha.is_positive(i), i == 5);
        }
        assert_eq!(alpha.as_f32(5), 0.25);
        let view = SampleValidity {
            valid: Validity::PerBand(BandMasksRef::new(&[3, 1], 2, 3).unwrap()),
            opacity: Opacity::U8(&[0, 128, 255]),
        };
        assert!(!view.is_sample_valid(0, 0));
        assert!(view.is_pixel_valid(1, Any));
        assert!(!view.is_pixel_valid(1, All));
        assert!(!view.is_pixel_valid(2, Any));
        assert_eq!(view.opacity.as_f32(1), 128.0);
        assert!(!view.opacity.is_positive(3));
    }

    #[test]
    fn eligibility_and_explicit_fill_semantics() {
        for v in [0.0_f32, -2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for (rule, want) in [
                (NumericEligibility::NonNan, !v.is_nan()),
                (NumericEligibility::Finite, v.is_finite()),
            ] {
                assert_eq!(rule.is_eligible_f32(v), want);
                assert_eq!(rule.is_eligible_f64(v.into()), want);
            }
        }
        let fill = StorageFill(0);
        let sentinel = NodataSentinel(-1);
        assert_eq!((*fill.value(), *sentinel.value()), (0, -1));
        assert_eq!((fill.into_inner(), sentinel.into_inner()), (0, -1));
    }
}
