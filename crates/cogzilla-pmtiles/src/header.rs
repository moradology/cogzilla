//! PMTiles v3 127-byte binary header parser, serializer, and coordinate bounds helpers.

use crate::PmTilesError;
use crate::hilbert::MAX_ZOOM;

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

impl std::fmt::Display for Compression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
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
            _ => Err(format!(
                "unknown PMTiles compression '{s}' (expected one of: unknown, none, gzip, brotli, zstd)"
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
        f.write_str(self.as_str())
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
            _ => Err(format!(
                "unknown PMTiles tile type '{s}' (expected one of: unknown, mvt, png, jpeg, webp, avif)"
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
        check_span("root_dir", root_dir_offset, root_dir_bytes)?;
        check_span("json_metadata", json_metadata_offset, json_metadata_bytes)?;
        check_span("leaf_dirs", leaf_dirs_offset, leaf_dirs_bytes)?;
        check_span("tile_data", tile_data_offset, tile_data_bytes)?;

        if root_dir_bytes == 0 {
            return Err(PmTilesError::InvalidHeader(
                "root_dir_bytes must be > 0".into(),
            ));
        }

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

    /// Geographic bounding box `[min_lon, min_lat, max_lon, max_lat]` in WGS84 degrees.
    pub fn wgs84_bounds(&self) -> [f64; 4] {
        if self.has_explicit_bounds() {
            [
                (self.min_lon_e7 as f64) / 1e7,
                (self.min_lat_e7 as f64) / 1e7,
                (self.max_lon_e7 as f64) / 1e7,
                (self.max_lat_e7 as f64) / 1e7,
            ]
        } else {
            [
                -180.0,
                -cogzilla_raster::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_raster::WEB_MERCATOR_MAX_LAT,
            ]
        }
    }

    /// Center `[lon, lat, zoom]` in WGS84 degrees and zoom level.
    pub fn center(&self) -> [f64; 3] {
        if self.center_lon_e7 != 0 || self.center_lat_e7 != 0 || self.center_zoom != 0 {
            [
                (self.center_lon_e7 as f64) / 1e7,
                (self.center_lat_e7 as f64) / 1e7,
                self.center_zoom.clamp(self.min_zoom, self.max_zoom) as f64,
            ]
        } else {
            let b = self.wgs84_bounds();
            [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), self.min_zoom as f64]
        }
    }

    /// True if the header records a valid non-degenerate geographic bounding box.
    pub fn has_explicit_bounds(&self) -> bool {
        self.min_lon_e7 < self.max_lon_e7 && self.min_lat_e7 < self.max_lat_e7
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
        if !self.has_explicit_bounds() {
            return true;
        }
        let [tw, ts, te, tn] = xyz_wgs84_bounds(z, x, y);
        let [aw, as_, ae, an] = self.wgs84_bounds();
        let south = ts.max(as_);
        let north = tn.min(an);
        // Longitude grid edges are exact. Allow for roundoff in inverse-Mercator latitude.
        let lat_roundoff = 2.0 * f64::EPSILON * north.abs().max(south.abs());
        te.min(ae) > tw.max(aw) && north - south > lat_roundoff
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
        if !self.has_explicit_bounds() {
            return (-180.0..=180.0).contains(&lon);
        }
        let [aw, as_, ae, an] = self.wgs84_bounds();
        lon >= aw - 1e-7 && lon <= ae + 1e-7 && lat >= as_ - 1e-7 && lat <= an + 1e-7
    }
}

/// WGS84 `[min_lon, min_lat, max_lon, max_lat]` of WebMercator XYZ tile `(z, x, y)`.
pub fn xyz_wgs84_bounds(z: u8, x: u32, y: u32) -> [f64; 4] {
    let n = (1u64 << z) as f64;
    // Evaluate each shared grid edge from its integer index, including the equator and dateline.
    let lon = |col: f64| 360.0 * (col / n) - 180.0;
    let lat = |row: f64| ((1.0 - 2.0 * row / n) * std::f64::consts::PI).sinh().atan().to_degrees();
    let (x, y) = (f64::from(x), f64::from(y));
    [lon(x), lat(y + 1.0), lon(x + 1.0), lat(y)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn global_header() -> PmTilesHeader {
        PmTilesHeader {
            root_dir_offset: 127,
            root_dir_bytes: 0,
            json_metadata_offset: 127,
            json_metadata_bytes: 0,
            leaf_dirs_offset: 127,
            leaf_dirs_bytes: 0,
            tile_data_offset: 127,
            tile_data_bytes: 0,
            addressed_tiles_count: 0,
            tile_entries_count: 0,
            tile_contents_count: 0,
            clustered: false,
            internal_compression: Compression::None,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 4,
            min_lon_e7: 0,
            min_lat_e7: 0,
            max_lon_e7: 0,
            max_lat_e7: 0,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        }
    }

    #[test]
    fn point_within_bounds_rejects_past_web_mercator_max_lat() {
        let h = global_header();
        assert_eq!(
            h.wgs84_bounds(),
            [
                -180.0,
                -cogzilla_raster::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_raster::WEB_MERCATOR_MAX_LAT,
            ]
        );
        assert!(h.point_within_bounds(0.0, cogzilla_raster::WEB_MERCATOR_MAX_LAT));
        assert!(h.point_within_bounds(0.0, -cogzilla_raster::WEB_MERCATOR_MAX_LAT));
        assert!(!h.point_within_bounds(0.0, 85.051129));
        assert!(!h.point_within_bounds(0.0, -85.051129));
    }

    #[test]
    fn compression_and_tile_type_display_from_str() {
        for c in [
            Compression::Unknown,
            Compression::None,
            Compression::Gzip,
            Compression::Brotli,
            Compression::Zstd,
        ] {
            assert_eq!(c.to_string().parse::<Compression>().unwrap(), c);
        }
        assert!("bogus".parse::<Compression>().unwrap_err().contains("gzip"));

        for t in [
            TileType::Unknown,
            TileType::Mvt,
            TileType::Png,
            TileType::Jpeg,
            TileType::Webp,
            TileType::Avif,
        ] {
            assert_eq!(t.to_string().parse::<TileType>().unwrap(), t);
        }
        assert_eq!("jpg".parse::<TileType>().unwrap(), TileType::Jpeg);
        assert!("bogus".parse::<TileType>().unwrap_err().contains("mvt"));
    }

    #[test]
    fn compression_from_byte_and_other_normalization() {
        assert_eq!(Compression::from_byte(0), Compression::Unknown);
        assert_eq!(Compression::from_byte(1), Compression::None);
        assert_eq!(Compression::from_byte(2), Compression::Gzip);
        assert_eq!(Compression::from_byte(3), Compression::Brotli);
        assert_eq!(Compression::from_byte(4), Compression::Zstd);
        assert_eq!(Compression::from_byte(99), Compression::Other(99));

        assert_eq!(Compression::Other(1).normalize(), Compression::None);
        assert_eq!(Compression::Other(1).as_str(), "none");
        assert_eq!(Compression::Other(2).normalize(), Compression::Gzip);
        assert_eq!(Compression::Other(99).normalize(), Compression::Other(99));
        assert_eq!(Compression::Other(99).as_str(), "other");
    }

    #[test]
    fn tile_within_bounds_accepts_z30_with_tight_e7_bounds() {
        let mut h = global_header();
        h.min_zoom = 30;
        h.max_zoom = 30;
        // Tight E7-rounded bounds of tile 30/536870912/536870912: [0, -0.0000003, 0.0000003, 0]
        h.min_lon_e7 = 0;
        h.min_lat_e7 = -3;
        h.max_lon_e7 = 3;
        h.max_lat_e7 = 0;

        let x = 536_870_912;
        let y = 536_870_912;
        assert!(h.tile_within_bounds(30, x, y));

        // Adjacent boundary-touching tiles at z30 must be rejected.
        assert!(!h.tile_within_bounds(30, x - 1, y), "west neighbor touches aw=0");
        assert!(!h.tile_within_bounds(30, x + 1, y), "east neighbor starts past ae=3e-7");
        assert!(!h.tile_within_bounds(30, x, y - 1), "north neighbor touches an=0");
        assert!(!h.tile_within_bounds(30, x, y + 1), "south neighbor ends past as=-3e-7");

        // Clearly out-of-bounds tiles at z30 must be rejected.
        assert!(!h.tile_within_bounds(30, 0, 0));
        assert!(!h.tile_within_bounds(30, x + 100, y + 100));
    }

    #[test]
    fn tile_within_bounds_rejects_low_zoom_boundary_touching_and_oob_tiles() {
        let mut h = global_header();
        h.min_zoom = 1;
        h.max_zoom = 4;
        // Exact WGS84 bounds of tile 1/0/0: lon [-180, 0], lat [0, ~85.0511288]
        h.min_lon_e7 = -1_800_000_000;
        h.min_lat_e7 = 0;
        h.max_lon_e7 = 0;
        h.max_lat_e7 = 850_511_288;

        assert!(h.tile_within_bounds(1, 0, 0));
        // Exact boundary-touching neighbors at z1
        assert!(!h.tile_within_bounds(1, 1, 0), "east neighbor touches lon=0");
        assert!(!h.tile_within_bounds(1, 0, 1), "south neighbor touches lat=0");
        // Diagonal out-of-bounds tile
        assert!(!h.tile_within_bounds(1, 1, 1));

        // Same check at z2: (2, 1, 1) is inside; (2, 2, 1) and (2, 1, 2) touch the boundary.
        assert!(h.tile_within_bounds(2, 1, 1));
        assert!(!h.tile_within_bounds(2, 2, 1));
        assert!(!h.tile_within_bounds(2, 1, 2));
        assert!(!h.tile_within_bounds(2, 3, 3));
    }

    #[test]
    fn tile_within_bounds_detects_one_e7_of_overlap() {
        let mut h = global_header();
        h.min_lon_e7 = -10_000_000;
        h.min_lat_e7 = -10_000_000;
        h.max_lon_e7 = 1;
        h.max_lat_e7 = 1;
        assert!(h.tile_within_bounds(1, 1, 0));
        h.max_lon_e7 = 0;
        assert!(!h.tile_within_bounds(1, 1, 0));
        assert!(h.tile_within_bounds(1, 0, 0));
        h.max_lat_e7 = 0;
        assert!(!h.tile_within_bounds(1, 0, 0));
    }

    #[test]
    fn tile_within_bounds_accepts_low_zoom_parent_of_tiny_archive() {
        let mut h = global_header();
        h.min_zoom = 1;
        h.max_zoom = 30;
        h.min_lon_e7 = 0;
        h.min_lat_e7 = -3;
        h.max_lon_e7 = 3;
        h.max_lat_e7 = 0;

        // Tile 1/1/1 covers lon [0, 180], lat [-85.05, 0], which contains the tiny archive.
        assert!(h.tile_within_bounds(1, 1, 1));
        // Adjacent z1 tiles only touch the archive along lon=0 or lat=0.
        assert!(!h.tile_within_bounds(1, 0, 1));
        assert!(!h.tile_within_bounds(1, 1, 0));
        assert!(!h.tile_within_bounds(1, 0, 0));
    }
}
