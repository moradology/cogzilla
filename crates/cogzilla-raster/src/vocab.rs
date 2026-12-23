//! Canonical plain-data geospatial vocabulary types shared across cogzilla crates.
//!
//! Re-exports [`Bounds`] and [`LonSpan`] from `pure-proj-core` and defines [`Size`], [`ValueRange`],
//! [`Crs`], [`ParseEnumError`], [`PixelWindow`], [`ByteRange`], and [`BandIndex`].

use std::fmt;
use std::num::NonZeroU16;
use std::ops::Range;
use std::str::FromStr;

// Geometry vocabulary lives in the external `pure-proj-core` crate; re-exported here so every
// workspace crate shares one nominal type.
pub use pure_proj_core::{Bounds, LonSpan};

/// Error returned when parsing a [`Crs`] from a string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseEnumError(pub String);

/// `Display` and `FromStr` for an enum that has `as_str` and `from_str_opt`.
macro_rules! impl_enum_text {
    ($ty:ty, $what:literal, $expected:literal) => {
        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl std::str::FromStr for $ty {
            type Err = crate::ParseEnumError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::from_str_opt(s).ok_or_else(|| {
                    crate::ParseEnumError(format!(
                        concat!(
                            "unknown ",
                            $what,
                            " '{}' (expected one of: ",
                            $expected,
                            ")"
                        ),
                        s
                    ))
                })
            }
        }
    };
}
pub(crate) use impl_enum_text;

/// `s` in ASCII lowercase, written to `buf` without allocating (`None` when it does not fit).
#[inline]
pub fn ascii_lower<'b, const N: usize>(s: &str, buf: &'b mut [u8; N]) -> Option<&'b str> {
    let bytes = s.as_bytes();
    if bytes.len() > N {
        return None;
    }
    for (dst, src) in buf.iter_mut().zip(bytes) {
        *dst = src.to_ascii_lowercase();
    }
    std::str::from_utf8(&buf[..bytes.len()]).ok()
}

impl std::fmt::Display for ParseEnumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseEnumError {}

/// 2D raster / tile dimensions in pixels (`width × height`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Size {
    /// Width in pixels (columns).
    pub width: u32,
    /// Height in pixels (rows).
    pub height: u32,
}

impl Size {
    /// Construct a [`Size`] from `width` and `height`.
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Construct a square [`Size`] with `width == height == side`.
    #[inline]
    pub const fn square(side: u32) -> Self {
        Self {
            width: side,
            height: side,
        }
    }

    /// Total number of pixels (`width * height`) without `u32` overflow.
    #[inline]
    pub const fn pixel_count(self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }

    /// Returns `true` when either `width == 0` or `height == 0`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

impl From<(u32, u32)> for Size {
    #[inline]
    fn from((width, height): (u32, u32)) -> Self {
        Self { width, height }
    }
}

impl From<Size> for (u32, u32) {
    #[inline]
    fn from(size: Size) -> Self {
        (size.width, size.height)
    }
}

/// Closed scalar value range `[min, max]` (used for rescaling, color ramps, and band limits).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueRange {
    /// Lower bound.
    pub min: f32,
    /// Upper bound.
    pub max: f32,
}

impl ValueRange {
    /// Construct a [`ValueRange`] from `min` and `max`.
    #[inline]
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    /// Returns `true` when both endpoints are finite and `min <= max`.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min <= self.max
    }
}

impl From<(f32, f32)> for ValueRange {
    #[inline]
    fn from((min, max): (f32, f32)) -> Self {
        Self { min, max }
    }
}

impl From<ValueRange> for (f32, f32) {
    #[inline]
    fn from(range: ValueRange) -> Self {
        (range.min, range.max)
    }
}

/// Canonical Coordinate Reference System (CRS) identifier.
///
/// Unifies EPSG codes, WKT1/WKT2 strings, and PROJ4 strings into a single strongly typed
/// value that round-trips cleanly via [`fmt::Display`] and [`FromStr`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Crs {
    /// EPSG registry code (e.g. `4326`, `3857`, `32610`).
    Epsg(u32),
    /// OGC WKT1 or WKT2 CRS definition string.
    Wkt(String),
    /// PROJ4 parameter string (e.g. `"+proj=utm +zone=10 +datum=WGS84"`).
    Proj4(String),
}

impl Crs {
    /// WGS84 geographic CRS (`EPSG:4326`).
    pub const WGS84: Self = Self::Epsg(4326);
    /// Web Mercator projected CRS (`EPSG:3857`).
    pub const WEB_MERCATOR: Self = Self::Epsg(3857);

    /// Return the EPSG code when this CRS is [`Crs::Epsg`], or `None` otherwise.
    #[inline]
    pub const fn epsg(&self) -> Option<u32> {
        match self {
            Self::Epsg(code) => Some(*code),
            Self::Wkt(_) | Self::Proj4(_) => None,
        }
    }
}

impl fmt::Display for Crs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Epsg(code) => write!(f, "EPSG:{code}"),
            Self::Wkt(wkt) => f.write_str(wkt),
            Self::Proj4(proj) => f.write_str(proj),
        }
    }
}

/// WKT1 and WKT2 top-level CRS keywords.
const WKT_KEYWORDS: &[&str] = &[
    "PROJCS",
    "GEOGCS",
    "GEOCCS",
    "VERT_CS",
    "COMPD_CS",
    "LOCAL_CS",
    "PROJCRS",
    "GEOGCRS",
    "GEODCRS",
    "VERTCRS",
    "COMPOUNDCRS",
    "BOUNDCRS",
    "ENGCRS",
    "PARAMETRICCRS",
    "TIMECRS",
];

fn is_wkt_crs(s: &str) -> bool {
    let trimmed = s.trim();
    if !(trimmed.ends_with(']') || trimmed.ends_with(')')) {
        return false;
    }
    let Some(open_pos) = trimmed.find(['[', '(']) else {
        return false;
    };
    let kw = trimmed[..open_pos].trim();
    WKT_KEYWORDS.iter().any(|k| kw.eq_ignore_ascii_case(k))
}

fn is_proj4_crs(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if lower.starts_with('+') {
        return lower.contains("proj=") || lower.contains("init=");
    }
    lower.starts_with("proj=") || lower.starts_with("init=")
}

fn parse_crs_identifier(s: &str) -> Option<Crs> {
    fn epsg(code: &str) -> Option<Crs> {
        if !code.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let code = code.parse().ok()?;
        (code > 0).then_some(Crs::Epsg(code))
    }
    if let Some(code) = s.strip_prefix("epsg:") {
        return epsg(code.trim());
    }
    let (definition, sep) = if let Some(urn) = s.strip_prefix("urn:ogc:def:crs:") {
        (urn, ':')
    } else {
        let url = s
            .strip_prefix("https://")
            .or_else(|| s.strip_prefix("http://"))?;
        if let Some(code) = url.strip_prefix("epsg.io/") {
            return epsg(code);
        }
        (url.strip_prefix("www.opengis.net/def/crs/")?, '/')
    };
    let (authority, rest) = definition.split_once(sep)?;
    let (version, code) = rest.split_once(sep)?;
    // OGC URNs allow an omitted version. Otherwise require dotted numeric components.
    if !(sep == ':' && version.is_empty())
        && !version
            .split('.')
            .all(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    match (authority, code) {
        ("epsg", _) => epsg(code),
        ("ogc", "crs84") => Some(Crs::WGS84),
        ("ogc", "84") if version == "2" => Some(Crs::WGS84),
        _ => None,
    }
}

impl FromStr for Crs {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ParseEnumError("empty CRS string".into()));
        }

        // 1. WKT1 / WKT2
        if is_wkt_crs(trimmed) {
            return Ok(Self::Wkt(trimmed.to_string()));
        }

        // 2. PROJ4 strings (check before EPSG URI/URN so `+init=epsg:4326` stays Proj4)
        if is_proj4_crs(trimmed) {
            return Ok(Self::Proj4(trimmed.to_string()));
        }

        let lower = trimmed.to_ascii_lowercase();

        match lower.as_str() {
            "crs84" | "crs:84" | "ogc:crs84" => return Ok(Self::WGS84),
            "esri:102100" | "esri:102113" => return Ok(Self::WEB_MERCATOR),
            _ => {}
        }
        if let Some(crs) = parse_crs_identifier(&lower) {
            return Ok(crs);
        }

        Err(ParseEnumError(format!(
            "invalid CRS '{s}' (expected EPSG:<code>, OGC:CRS84, OGC URI, WKT, or PROJ4 string)"
        )))
    }
}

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
        [
            self.cols.start,
            self.rows.start,
            self.cols.end,
            self.rows.end,
        ]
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
