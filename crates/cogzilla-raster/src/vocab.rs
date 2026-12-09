//! Canonical plain-data geospatial vocabulary types shared across cogzilla crates.
//!
//! Re-exports [`Bounds`], [`Size`], [`ValueRange`], [`Crs`], and [`LonSpan`] from `pure-proj` and
//! defines [`PixelWindow`], [`ByteRange`], and [`BandIndex`].

use std::fmt;
use std::num::NonZeroU16;
use std::ops::Range;

// Geometry/CRS vocabulary lives in the external `pure-proj` crate; re-exported here so every
// workspace crate shares one nominal type.
pub use pure_proj::{Bounds, Crs, LonSpan, Size, ValueRange};

/// Checked non-empty half-open 2D pixel window `[col_start..col_end) × [row_start..row_end)`.
///
/// Both column and row ranges are zero-based and guaranteed non-empty (`start < end`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PixelWindow {
    cols: Range<u32>,
    rows: Range<u32>,
}

impl PixelWindow {
    /// Construct a validated half-open [`PixelWindow`], returning `None` if either range is
    /// empty or reversed (`start >= end`).
    #[inline]
    pub fn new(cols: Range<u32>, rows: Range<u32>) -> Option<Self> {
        (cols.start < cols.end && rows.start < rows.end).then_some(Self { cols, rows })
    }

    /// Construct a validated half-open [`PixelWindow`] from `[x0, y0, x1, y1]`
    /// (`[col_start, row_start, col_end, row_end]`), returning `None` if empty or reversed.
    #[inline]
    pub fn from_xy_bounds([x0, y0, x1, y1]: [u32; 4]) -> Option<Self> {
        Self::new(x0..x1, y0..y1)
    }

    /// Return this window as half-open `[col_start, row_start, col_end, row_end]` (`[x0, y0, x1, y1]`).
    #[inline]
    pub const fn to_xy_bounds(&self) -> [u32; 4] {
        [self.cols.start, self.rows.start, self.cols.end, self.rows.end]
    }

    /// Half-open column range `col_start..col_end`.
    #[inline]
    pub fn cols(&self) -> Range<u32> {
        self.cols.clone()
    }

    /// Half-open row range `row_start..row_end`.
    #[inline]
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// Inclusive start column index.
    #[inline]
    pub const fn col_start(&self) -> u32 {
        self.cols.start
    }

    /// Exclusive end column index.
    #[inline]
    pub const fn col_end(&self) -> u32 {
        self.cols.end
    }

    /// Inclusive start row index.
    #[inline]
    pub const fn row_start(&self) -> u32 {
        self.rows.start
    }

    /// Exclusive end row index.
    #[inline]
    pub const fn row_end(&self) -> u32 {
        self.rows.end
    }

    /// Window width in pixels (`col_end - col_start`), always `>= 1`.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.cols.end - self.cols.start
    }

    /// Window height in pixels (`row_end - row_start`), always `>= 1`.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.rows.end - self.rows.start
    }

    /// Window dimensions as a [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width(), self.height())
    }
}

/// Half-open byte range `[start, end)` within a byte stream or object.
///
/// Unifies the two byte-range conventions used across storage layers — half-open
/// `[start, end)` bounds and `(offset, len)` pairs — into a single explicit value type
/// so callers cannot accidentally pass a length where an exclusive end offset is expected.
///
/// # Examples
///
/// ```
/// use cogzilla_raster::ByteRange;
///
/// let range = ByteRange::from_start_end(16, 48).unwrap();
/// assert_eq!(range.len(), 32);
/// assert!(!range.is_empty());
/// assert_eq!(range.to_offset_len(), (16, 32));
/// assert_eq!(range.to_string(), "bytes 16..48");
///
/// assert_eq!(ByteRange::from_offset_len(16, 32), Some(range));
/// assert_eq!(ByteRange::from_start_end(48, 16), None);
/// assert_eq!(ByteRange::from_offset_len(u64::MAX, 1), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteRange {
    /// Inclusive start byte offset.
    pub start: u64,
    /// Exclusive end byte offset (`end >= start` for ranges built via constructors).
    pub end: u64,
}

impl ByteRange {
    /// Construct a half-open [`ByteRange`] `[start, end)`, returning `None` if `end < start`.
    #[inline]
    pub const fn from_start_end(start: u64, end: u64) -> Option<Self> {
        if end < start {
            None
        } else {
            Some(Self { start, end })
        }
    }

    /// Construct a [`ByteRange`] from a byte `offset` and byte `len`, returning `None`
    /// if `offset + len` overflows `u64`.
    #[inline]
    pub const fn from_offset_len(offset: u64, len: u64) -> Option<Self> {
        match offset.checked_add(len) {
            Some(end) => Some(Self { start: offset, end }),
            None => None,
        }
    }

    /// Number of bytes covered by this range (`end.saturating_sub(start)`).
    #[inline]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when this range covers zero bytes (`len() == 0`).
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Convert this half-open range into an `(offset, len)` pair.
    #[inline]
    pub const fn to_offset_len(self) -> (u64, u64) {
        (self.start, self.len())
    }

    /// Borrow the half-open subslice `bytes[start..end]`, returning `None` if `end < start`,
    /// if either offset cannot be converted to `usize`, or if `end > bytes.len()`.
    #[inline]
    pub fn slice(self, bytes: &[u8]) -> Option<&[u8]> {
        if self.end < self.start {
            return None;
        }
        let start = usize::try_from(self.start).ok()?;
        let end = usize::try_from(self.end).ok()?;
        bytes.get(start..end)
    }
}

impl fmt::Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bytes {}..{}", self.start, self.end)
    }
}

/// 1-based user-facing raster band number (`1..=65535`).
///
/// Backed by [`NonZeroU16`] so `BandIndex` is guaranteed non-zero at the type level
/// (and `Option<BandIndex>` benefits from null-pointer niche optimization, remaining 2 bytes)
/// while making conversions between 1-based external band numbers (GDAL / TiTiler / STAC)
/// and 0-based internal array indices explicit.
///
/// # Examples
///
/// ```
/// use cogzilla_raster::BandIndex;
///
/// let red = BandIndex::new(1).unwrap();
/// assert_eq!(red.one_based(), 1);
/// assert_eq!(red.zero_based(), 0);
/// assert_eq!(red.to_string(), "1");
///
/// let nir = BandIndex::from_zero_based(3).unwrap();
/// assert_eq!(nir.one_based(), 4);
/// assert!(red < nir);
///
/// assert_eq!(BandIndex::new(0), None);
/// assert_eq!(BandIndex::from_zero_based(u16::MAX), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandIndex(NonZeroU16);

impl BandIndex {
    /// Construct a [`BandIndex`] from a 1-based band number, returning `None` for `0`.
    #[inline]
    pub const fn new(one_based: u16) -> Option<Self> {
        match NonZeroU16::new(one_based) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// Construct a [`BandIndex`] from a 0-based internal band index, returning `None`
    /// if `zero_based + 1` overflows `u16` (i.e. `zero_based == u16::MAX`).
    #[inline]
    pub const fn from_zero_based(zero_based: u16) -> Option<Self> {
        match zero_based.checked_add(1) {
            Some(one_based) => Self::new(one_based),
            None => None,
        }
    }

    /// Return the 1-based user-facing band number (`>= 1`).
    #[inline]
    pub const fn one_based(self) -> u16 {
        self.0.get()
    }

    /// Return the 0-based internal band index (`one_based() - 1`).
    #[inline]
    pub const fn zero_based(self) -> u16 {
        self.0.get() - 1
    }
}

impl fmt::Display for BandIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests;
