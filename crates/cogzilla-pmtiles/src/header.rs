//! PMTiles v3 127-byte binary header parser, serializer, and coordinate bounds helpers.

use crate::PmTilesError;
use crate::hilbert::MAX_ZOOM;
use cogzilla_raster::Wgs84Extent;

/// Exact byte length of the PMTiles v3 binary header.
pub const PMTILES_HEADER_LEN: usize = 127;

/// Speculative initial read window (16 KiB) covering the 127-byte header, root directory,
/// and inline JSON metadata in a single HTTP Range GET for most archives.
pub const SPECULATIVE_OPEN_BYTES: u64 = 16_384;

const PMTILES_MAGIC: &[u8; 7] = b"PMTiles";
const PMTILES_SPEC_VERSION: u8 = 3;

/// Internal/tile compression identifier (header bytes 97 and 98).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compression {
    Unknown,
    None,
    Gzip,
    Brotli,
    Zstd,
    Other(u8),
}

impl Compression {
    /// Decode a PMTiles v3 compression wire byte (`0 = Unknown`, `1 = None`, `2 = Gzip`,
    /// `3 = Brotli`, `4 = Zstd`, anything else = `Other(v)`).
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Unknown,
            1 => Self::None,
            2 => Self::Gzip,
            3 => Self::Brotli,
            4 => Self::Zstd,
            other => Self::Other(other),
        }
    }

    /// Alias for [`Self::from_u8`].
    #[inline]
    pub const fn from_byte(v: u8) -> Self {
        Self::from_u8(v)
    }

    /// Canonicalize any `Other(v)` variant whose wire code corresponds to a known compression
    /// (for example, `Compression::Other(1)` normalizes to `Compression::None`).
    #[inline]
    pub const fn normalize(self) -> Self {
        match self {
            Self::Other(v) => Self::from_u8(v),
            known => known,
        }
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::None => 1,
            Self::Gzip => 2,
            Self::Brotli => 3,
            Self::Zstd => 4,
            Self::Other(v) => v,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self.normalize() {
            Self::Unknown => "unknown",
            Self::None => "none",
            Self::Gzip => "gzip",
            Self::Brotli => "brotli",
            Self::Zstd => "zstd",
            Self::Other(_) => "other",
        }
    }
}

fn parse_other(s: &str) -> Option<u8> {
    let code = s.strip_prefix("other(")?.strip_suffix(')')?;
    code.parse().ok()
}

impl std::fmt::Display for Compression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Other(n) => write!(f, "other({n})"),
            _ => f.write_str(self.as_str()),
        }
    }
}

impl std::str::FromStr for Compression {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unknown" => Ok(Self::Unknown),
            "none" => Ok(Self::None),
            "gzip" => Ok(Self::Gzip),
            "brotli" => Ok(Self::Brotli),
            "zstd" => Ok(Self::Zstd),
            other => parse_other(other).map(Self::from_u8).ok_or_else(|| format!(
                "unknown PMTiles compression '{s}' (expected one of: unknown, none, gzip, brotli, zstd, other(n))"
            )),
        }
    }
}

/// Stored tile payload format (header byte 99).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileType {
    Unknown,
    Mvt,
    Png,
    Jpeg,
    Webp,
    Avif,
    Other(u8),
}

impl TileType {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Unknown,
            1 => Self::Mvt,
            2 => Self::Png,
            3 => Self::Jpeg,
            4 => Self::Webp,
            5 => Self::Avif,
            other => Self::Other(other),
        }
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Mvt => 1,
            Self::Png => 2,
            Self::Jpeg => 3,
            Self::Webp => 4,
            Self::Avif => 5,
            Self::Other(v) => v,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Mvt => "mvt",
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Other(_) => "other",
        }
    }

    pub const fn content_type(self) -> Option<&'static str> {
        match self {
            Self::Mvt => Some("application/vnd.mapbox-vector-tile"),
            Self::Png => Some("image/png"),
            Self::Jpeg => Some("image/jpeg"),
            Self::Webp => Some("image/webp"),
            Self::Avif => Some("image/avif"),
            Self::Unknown | Self::Other(_) => None,
        }
    }

    pub const fn default_ext(self) -> Option<&'static str> {
        match self {
            Self::Mvt => Some("mvt"),
            Self::Png => Some("png"),
            Self::Jpeg => Some("jpg"),
            Self::Webp => Some("webp"),
            Self::Avif => Some("avif"),
            Self::Unknown | Self::Other(_) => None,
        }
    }
}

impl std::fmt::Display for TileType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Other(n) => write!(f, "other({n})"),
            _ => f.write_str(self.as_str()),
        }
    }
}

impl std::str::FromStr for TileType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unknown" => Ok(Self::Unknown),
            "mvt" => Ok(Self::Mvt),
            "png" => Ok(Self::Png),
            "jpeg" | "jpg" => Ok(Self::Jpeg),
            "webp" => Ok(Self::Webp),
            "avif" => Ok(Self::Avif),
            other => parse_other(other).map(Self::from_u8).ok_or_else(|| format!(
                "unknown PMTiles tile type '{s}' (expected one of: unknown, mvt, png, jpeg, webp, avif, other(n))"
            )),
        }
    }
}

/// Parsed 127-byte PMTiles v3 archive header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PmTilesHeader {
    pub root_dir_offset: u64,
    pub root_dir_bytes: u64,
    pub json_metadata_offset: u64,
    pub json_metadata_bytes: u64,
    pub leaf_dirs_offset: u64,
    pub leaf_dirs_bytes: u64,
    pub tile_data_offset: u64,
    pub tile_data_bytes: u64,
    pub addressed_tiles_count: u64,
    pub tile_entries_count: u64,
    pub tile_contents_count: u64,
    pub clustered: bool,
    pub internal_compression: Compression,
    pub tile_compression: Compression,
    pub tile_type: TileType,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub min_lon_e7: i32,
    pub min_lat_e7: i32,
    pub max_lon_e7: i32,
    pub max_lat_e7: i32,
    pub center_zoom: u8,
    pub center_lon_e7: i32,
    pub center_lat_e7: i32,
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Validate that the root directory span is non-empty, does not overlap the 127-byte header,
/// does not overflow `u64`, and fits within the 16 KiB initial speculative read window.
pub(crate) fn check_root_dir_span(offset: u64, bytes: u64) -> Result<(), PmTilesError> {
    if bytes == 0 {
        return Err(PmTilesError::InvalidHeader(
            "root_dir_bytes must be > 0".into(),
        ));
    }
    if offset < PMTILES_HEADER_LEN as u64 {
        return Err(PmTilesError::InvalidHeader(format!(
            "root_dir offset {offset} overlaps 127-byte PMTiles header"
        )));
    }
    let end = offset.checked_add(bytes).ok_or_else(|| {
        PmTilesError::InvalidHeader(format!("root_dir span ({offset} + {bytes}) overflows u64"))
    })?;
    if end > SPECULATIVE_OPEN_BYTES {
        return Err(PmTilesError::InvalidHeader(format!(
            "root directory ({offset}..{end}) exceeds {SPECULATIVE_OPEN_BYTES}-byte initial read window"
        )));
    }
    Ok(())
}

impl PmTilesHeader {
    /// Parse and validate a PMTiles v3 127-byte header from the leading bytes of an archive.
    pub fn parse(buf: &[u8]) -> Result<Self, PmTilesError> {
        if buf.len() < PMTILES_HEADER_LEN {
            return Err(PmTilesError::InvalidHeader(format!(
                "PMTiles header truncated: expected {PMTILES_HEADER_LEN} bytes, got {}",
                buf.len()
            )));
        }
        if &buf[0..7] != PMTILES_MAGIC {
            return Err(PmTilesError::InvalidHeader(
                "invalid PMTiles magic bytes (expected 'PMTiles')".into(),
            ));
        }
        if buf[7] != PMTILES_SPEC_VERSION {
            return Err(PmTilesError::UnsupportedVersion(buf[7]));
        }

        let root_dir_offset = read_u64_le(buf, 8);
        let root_dir_bytes = read_u64_le(buf, 16);
        let json_metadata_offset = read_u64_le(buf, 24);
        let json_metadata_bytes = read_u64_le(buf, 32);
        let leaf_dirs_offset = read_u64_le(buf, 40);
        let leaf_dirs_bytes = read_u64_le(buf, 48);
        let tile_data_offset = read_u64_le(buf, 56);
        let tile_data_bytes = read_u64_le(buf, 64);

        let check_span = |name: &str, off: u64, len: u64| -> Result<(), PmTilesError> {
            if len > 0 && off < PMTILES_HEADER_LEN as u64 {
                return Err(PmTilesError::InvalidHeader(format!(
                    "{name} offset {off} overlaps 127-byte PMTiles header"
                )));
            }
            if off.checked_add(len).is_none() {
                return Err(PmTilesError::InvalidHeader(format!(
                    "{name} span ({off} + {len}) overflows u64"
                )));
            }
            Ok(())
        };
        check_root_dir_span(root_dir_offset, root_dir_bytes)?;
        check_span("json_metadata", json_metadata_offset, json_metadata_bytes)?;
        check_span("leaf_dirs", leaf_dirs_offset, leaf_dirs_bytes)?;
        check_span("tile_data", tile_data_offset, tile_data_bytes)?;

        let min_zoom = buf[100];
        let max_zoom = buf[101];
        if min_zoom > max_zoom {
            return Err(PmTilesError::InvalidHeader(format!(
                "min_zoom ({min_zoom}) > max_zoom ({max_zoom})"
            )));
        }
        if max_zoom > MAX_ZOOM {
            return Err(PmTilesError::InvalidHeader(format!(
                "max_zoom ({max_zoom}) exceeds supported WebMercator range 0..={MAX_ZOOM}"
            )));
        }

        Ok(Self {
            root_dir_offset,
            root_dir_bytes,
            json_metadata_offset,
            json_metadata_bytes,
            leaf_dirs_offset,
            leaf_dirs_bytes,
            tile_data_offset,
            tile_data_bytes,
            addressed_tiles_count: read_u64_le(buf, 72),
            tile_entries_count: read_u64_le(buf, 80),
            tile_contents_count: read_u64_le(buf, 88),
            clustered: buf[96] == 1,
            internal_compression: Compression::from_u8(buf[97]),
            tile_compression: Compression::from_u8(buf[98]),
            tile_type: TileType::from_u8(buf[99]),
            min_zoom,
            max_zoom,
            min_lon_e7: read_i32_le(buf, 102),
            min_lat_e7: read_i32_le(buf, 106),
            max_lon_e7: read_i32_le(buf, 110),
            max_lat_e7: read_i32_le(buf, 114),
            center_zoom: buf[118],
            center_lon_e7: read_i32_le(buf, 119),
            center_lat_e7: read_i32_le(buf, 123),
        })
    }

    /// Serialize this header into its canonical 127-byte PMTiles v3 representation.
    pub fn encode(&self) -> [u8; PMTILES_HEADER_LEN] {
        let mut out = [0u8; PMTILES_HEADER_LEN];
        out[0..7].copy_from_slice(PMTILES_MAGIC);
        out[7] = PMTILES_SPEC_VERSION;
        out[8..16].copy_from_slice(&self.root_dir_offset.to_le_bytes());
        out[16..24].copy_from_slice(&self.root_dir_bytes.to_le_bytes());
        out[24..32].copy_from_slice(&self.json_metadata_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.json_metadata_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&self.leaf_dirs_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.leaf_dirs_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&self.tile_data_offset.to_le_bytes());
        out[64..72].copy_from_slice(&self.tile_data_bytes.to_le_bytes());
        out[72..80].copy_from_slice(&self.addressed_tiles_count.to_le_bytes());
        out[80..88].copy_from_slice(&self.tile_entries_count.to_le_bytes());
        out[88..96].copy_from_slice(&self.tile_contents_count.to_le_bytes());
        out[96] = u8::from(self.clustered);
        out[97] = self.internal_compression.to_u8();
        out[98] = self.tile_compression.to_u8();
        out[99] = self.tile_type.to_u8();
        out[100] = self.min_zoom;
        out[101] = self.max_zoom;
        out[102..106].copy_from_slice(&self.min_lon_e7.to_le_bytes());
        out[106..110].copy_from_slice(&self.min_lat_e7.to_le_bytes());
        out[110..114].copy_from_slice(&self.max_lon_e7.to_le_bytes());
        out[114..118].copy_from_slice(&self.max_lat_e7.to_le_bytes());
        out[118] = self.center_zoom;
        out[119..123].copy_from_slice(&self.center_lon_e7.to_le_bytes());
        out[123..127].copy_from_slice(&self.center_lat_e7.to_le_bytes());
        out
    }

    /// Declared, non-degenerate geographic coverage, including Pacific archives.
    pub fn wgs84_extent(&self) -> Option<Wgs84Extent> {
        let extent = Wgs84Extent::from_bounds([
            self.min_lon_e7 as f64 / 1e7,
            self.min_lat_e7 as f64 / 1e7,
            self.max_lon_e7 as f64 / 1e7,
            self.max_lat_e7 as f64 / 1e7,
        ])?;
        (extent.longitude().width() > 0.0 && self.min_lat_e7 < self.max_lat_e7).then_some(extent)
    }

    /// Geographic bounds in RFC 7946 order, defaulting to global Web Mercator.
    pub fn wgs84_bounds(&self) -> [f64; 4] {
        self.wgs84_extent().map_or(
            [
                -180.0,
                -cogzilla_raster::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_raster::WEB_MERCATOR_MAX_LAT,
            ],
            Wgs84Extent::to_array,
        )
    }

    /// Center `[lon, lat, zoom]` in WGS84 degrees and zoom level.
    pub fn center(&self) -> [f64; 3] {
        if self.center_lon_e7 != 0 || self.center_lat_e7 != 0 || self.center_zoom != 0 {
            [
                (self.center_lon_e7 as f64) / 1e7,
                (self.center_lat_e7 as f64) / 1e7,
                self.center_zoom.max(self.min_zoom).min(self.max_zoom) as f64,
            ]
        } else {
            let b = self.wgs84_bounds();
            [
                self.wgs84_extent()
                    .map_or(0.0, |extent| extent.longitude().midpoint()),
                0.5 * (b[1] + b[3]),
                self.min_zoom as f64,
            ]
        }
    }

    /// True if the header records a valid non-degenerate geographic bounding box.
    pub fn has_explicit_bounds(&self) -> bool {
        self.wgs84_extent().is_some()
    }

    /// True if XYZ tile `(z, x, y)` falls within `[min_zoom..=max_zoom]`, WebMercator matrix
    /// bounds `0..2^z`, and (when declared) overlaps the archive's WGS84 bounds.
    pub fn tile_within_bounds(&self, z: u8, x: u32, y: u32) -> bool {
        if z < self.min_zoom || z > self.max_zoom || z > MAX_ZOOM {
            return false;
        }
        let n = 1u64 << (z as u32);
        if (x as u64) >= n || (y as u64) >= n {
            return false;
        }
        let Some(extent) = self.wgs84_extent() else {
            return true;
        };
        let [tw, ts, te, tn] = xyz_wgs84_bounds(z, x, y);
        let [_, as_, _, an] = extent.to_array();
        let south = ts.max(as_);
        let north = tn.min(an);
        // Longitude grid edges are exact. Allow for roundoff in inverse-Mercator latitude.
        let lat_roundoff = 2.0 * f64::EPSILON * north.abs().max(south.abs());
        north - south > lat_roundoff
            && extent
                .segments()
                .into_iter()
                .any(|[w, e]| te.min(e) > tw.max(w))
    }

    /// True if `(lon, lat)` falls within `[min_lon..=max_lon] × [min_lat..=max_lat]` (or global WebMercator).
    pub fn point_within_bounds(&self, lon: f64, lat: f64) -> bool {
        if !lon.is_finite()
            || !lat.is_finite()
            || !(-cogzilla_raster::WEB_MERCATOR_MAX_LAT..=cogzilla_raster::WEB_MERCATOR_MAX_LAT)
                .contains(&lat)
        {
            return false;
        }
        let Some(extent) = self.wgs84_extent() else {
            return (-180.0..=180.0).contains(&lon);
        };
        let [_, as_, _, an] = extent.to_array();
        lat >= as_ - 1e-7
            && lat <= an + 1e-7
            && extent
                .segments()
                .into_iter()
                .any(|[w, e]| lon >= w - 1e-7 && lon <= e + 1e-7)
    }
}

/// WGS84 `[min_lon, min_lat, max_lon, max_lat]` of WebMercator XYZ tile `(z, x, y)`.
pub fn xyz_wgs84_bounds(z: u8, x: u32, y: u32) -> [f64; 4] {
    let n = 2.0_f64.powi(i32::from(z));
    // Evaluate each shared grid edge from its integer index, including the equator and dateline.
    let lon = |col: f64| 360.0 * (col / n) - 180.0;
    let lat = |row: f64| {
        ((1.0 - 2.0 * row / n) * std::f64::consts::PI)
            .sinh()
            .atan()
            .to_degrees()
    };
    let (x, y) = (f64::from(x), f64::from(y));
    [lon(x), lat(y + 1.0), lon(x + 1.0), lat(y)]
}

#[cfg(test)]
mod tests;
