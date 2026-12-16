//! Semantic request values shared by native and browser adapters.
use std::num::{NonZeroU32, NonZeroUsize};

/// An exact tile margin in half-pixel units, including zero after cropping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HalfPixels(u16);

impl HalfPixels {
    pub fn from_f64(pixels: f64) -> Result<Self, &'static str> {
        if !pixels.is_finite() {
            return Err("expected a finite number");
        }
        if pixels < 0.0 {
            return Err("Input should be a number greater than 0");
        }
        if pixels > 256.0 {
            return Err("buffer must be at most 256 pixels");
        }
        let units = pixels * 2.0;
        if units.fract() != 0.0 {
            return Err("buffer must be a multiple of 0.5");
        }
        Ok(Self(units as u16))
    }

    /// Padding on both sides adds this many whole pixels to a tile dimension.
    pub const fn units(self) -> u16 {
        self.0
    }

    pub fn pixels(self) -> f32 {
        f32::from(self.0) / 2.0
    }

    /// Add internal algorithm halo pixels on top of an already-validated user buffer.
    pub fn checked_add_pixels(self, extra_px: u16) -> Result<Self, &'static str> {
        let extra_units = extra_px
            .checked_mul(2)
            .ok_or("buffer overflow after adding algorithm halo")?;
        self.0
            .checked_add(extra_units)
            .map(Self)
            .ok_or("buffer overflow after adding algorithm halo")
    }
}

/// Omission is distinct from an explicit zero (accepted for vector tiles only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TileBuffer {
    #[default]
    Default,
    Explicit(HalfPixels),
}

impl TileBuffer {
    pub fn parse_f64(value: Option<f64>, allow_zero: bool) -> Result<Self, &'static str> {
        let Some(value) = value else {
            return Ok(Self::Default);
        };
        if value.is_finite() && value < 0.0 && allow_zero {
            return Err("Input should be greater than or equal to 0");
        }
        let margin = HalfPixels::from_f64(value)?;
        if margin.units() == 0 && !allow_zero {
            return Err("Input should be a number greater than 0");
        }
        Ok(Self::Explicit(margin))
    }

    pub fn pixels(self) -> f32 {
        match self {
            Self::Default => 0.0,
            Self::Explicit(margin) => margin.pixels(),
        }
    }
}

/// A longest-side limit. Zero on the wire requests native resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxSize {
    Native,
    Limited(NonZeroU32),
}

impl MaxSize {
    pub const fn from_raw(value: u32) -> Self {
        match NonZeroU32::new(value) {
            Some(n) => Self::Limited(n),
            None => Self::Native,
        }
    }

    pub const fn as_limit(self) -> Option<NonZeroU32> {
        match self {
            Self::Native => None,
            Self::Limited(n) => Some(n),
        }
    }

    /// Apply an independent output ceiling to a requested size.
    pub fn capped(self, ceiling: u32) -> u32 {
        self.as_limit().map_or(ceiling, |n| n.get().min(ceiling))
    }

    pub const fn to_raw(self) -> u32 {
        match self {
            Self::Native => 0,
            Self::Limited(n) => n.get(),
        }
    }
}

impl From<u32> for MaxSize {
    fn from(value: u32) -> Self {
        Self::from_raw(value)
    }
}

/// A tile zoom checked before any narrowing at a JavaScript boundary.
/// The selected tile matrix set can impose a smaller range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Zoom(u8);

impl Zoom {
    pub fn from_f64(value: f64) -> Result<Self, String> {
        if !(0.0..=255.0).contains(&value) || value.fract() != 0.0 {
            return Err(format!("invalid tile zoom z={value} (must be in 0..=255)"));
        }
        Ok(Self(value as u8))
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

/// One-based source band number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandIndex(NonZeroUsize);

impl BandIndex {
    pub fn new(index: usize) -> Option<Self> {
        NonZeroUsize::new(index).map(Self)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    pub const fn zero_based(self) -> usize {
        self.get() - 1
    }
}

/// Bound render fan-out even for repeated indices. At 64 bands one 256×256
/// f64 canvas is 32 MiB. Larger grids are also subject to working-memory admission.
pub const MAX_BIDX_BANDS: usize = 64;

/// Validate a supplied selection. Callers handle omission separately.
pub fn validate_bidx_selection(bands: &[u16], max_bands: usize) -> Result<(), String> {
    if bands.is_empty() {
        return Err("bidx must contain at least one 1-based band index".into());
    }
    if bands.len() > max_bands {
        return Err(format!(
            "bidx supports at most {max_bands} bands, got {}",
            bands.len()
        ));
    }
    if bands
        .iter()
        .any(|&b| BandIndex::new(usize::from(b)).is_none())
    {
        return Err("bidx band indices are 1-based and must be >= 1 (got 0)".into());
    }
    Ok(())
}

/// A count of uniform histogram bins. Explicit edge lists are a separate option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistogramBins(NonZeroU32);

impl TryFrom<usize> for HistogramBins {
    type Error = &'static str;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        u32::try_from(value)
            .ok()
            .and_then(Self::new)
            .ok_or("histogram_bins must be a positive 32-bit integer")
    }
}

impl HistogramBins {
    pub fn new(count: u32) -> Option<Self> {
        NonZeroU32::new(count).map(Self)
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_and_limited_sizes_round_trip() {
        for (raw, dims) in [
            (0, (8192, 4096)),
            (1, (1, 1)),
            (1024, (1024, 512)),
            (u32::MAX, (8192, 4096)),
        ] {
            let size = MaxSize::from(raw);
            assert_eq!(size.to_raw(), raw);
            assert_eq!(size.as_limit(), NonZeroU32::new(raw));
            assert_eq!(crate::plan::dims::max_size_dims(8192, 4096, raw), dims);
        }
    }

    #[test]
    fn checked_scalar_inputs() {
        assert_eq!(TileBuffer::parse_f64(None, false), Ok(TileBuffer::Default));
        assert_eq!(HalfPixels::from_f64(-0.0).unwrap().units(), 0);
        assert_eq!(
            TileBuffer::parse_f64(Some(-1.0), true),
            Err("Input should be greater than or equal to 0")
        );
        for (value, units) in [(0.5, 1), (256.0, 512)] {
            assert_eq!(HalfPixels::from_f64(value).unwrap().units(), units);
        }
        assert_eq!(
            HalfPixels::from_f64(256.0)
                .unwrap()
                .checked_add_pixels(2)
                .unwrap()
                .units(),
            516
        );
        for z in [0.0, 12.0, 255.0] {
            assert_eq!(Zoom::from_f64(z).unwrap().get(), z as u8);
        }
        for z in [
            -1.0,
            0.5,
            256.0,
            4294967296.0,
            1e300,
            f64::NAN,
            f64::INFINITY,
        ] {
            assert!(Zoom::from_f64(z).is_err());
        }
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(crate::TerrainRgbSpec::new(v, 0.1).is_err());
            assert!(crate::TerrainRgbSpec::new(0.0, v).is_err());
        }
        for interval in [0.0, -1.0] {
            assert!(crate::TerrainRgbSpec::new(0.0, interval).is_err());
        }
    }
}
