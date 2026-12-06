//! All 13 OGC TileMatrixSet 2.0 definitions matching TiTiler 2.4 / `morecantile`.
//! Auto-generated from `morecantile` so every matrix's `scaleDenominator`, `cellSize`,
//! `pointOfOrigin`, `matrixWidth`, and `matrixHeight` matches TiTiler bit-for-bit.

use cogzilla_proj::CrsModel;
use cogzilla_proj::crs::EdgeBoundsAcc;
use cogzilla_raster::{Affine2D, TileCoord};

use crate::{GeoBox, TmsError};

/// Definition of a single zoom level (tile matrix) within an OGC [`TmsDef`].
///
/// `origin_x` and `origin_y` are always stored in `(easting/lon, northing/lat)` order regardless
/// of [`TmsDef::ordered_axes`] or [`TmsDef::invert_axis`]; axis inversion is only applied when
/// serializing OGC JSON via [`TmsDef::to_ogc_json`].
#[derive(Debug, Clone, Copy)]
pub struct TileMatrixDef {
    /// Canonical OGC tile matrix identifier (usually `"0"`, `"1"`, ..., or negative in `CDB1GlobalGrid`).
    pub id: &'static str,
    /// OGC scale denominator (relative to 0.28 mm standard pixel size).
    pub scale_denominator: f64,
    /// Ground resolution per pixel in CRS units (metres for projected CRSes, degrees for geographic).
    pub cell_size: f64,
    /// Upper-left corner X coordinate (easting or longitude) in CRS units.
    pub origin_x: f64,
    /// Upper-left corner Y coordinate (northing or latitude) in CRS units.
    pub origin_y: f64,
    /// Native tile width in pixels.
    pub tile_width: u32,
    /// Native tile height in pixels.
    pub tile_height: u32,
    /// Number of tile columns across the matrix.
    pub matrix_width: u64,
    /// Number of tile rows across the matrix.
    pub matrix_height: u64,
    /// Variable-width bands, sorted by row. Unlisted rows have unit coalescence.
    pub variable_matrix_widths: &'static [VariableMatrixWidth],
}

/// A run of matrix rows whose tiles span `coalesce` nominal columns each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariableMatrixWidth {
    /// Number of nominal columns per tile (at least one).
    pub coalesce: u32,
    /// First row, inclusive.
    pub min_tile_row: u32,
    /// Last row, inclusive.
    pub max_tile_row: u32,
}

impl TileMatrixDef {
    fn band_at(&self, row: u64) -> (u64, u32) {
        for b in self.variable_matrix_widths {
            if row < u64::from(b.min_tile_row) {
                return (u64::from(b.min_tile_row) - 1, 1);
            }
            if row <= u64::from(b.max_tile_row) {
                return (u64::from(b.max_tile_row), b.coalesce.max(1));
            }
        }
        (u64::MAX, 1)
    }

    // Include ordinary rows between variable-width bands.
    fn row_bands(&self, mut row: u64, last: u64) -> impl Iterator<Item = (u64, u64, u32)> + '_ {
        std::iter::from_fn(move || {
            if row > last {
                return None;
            }
            let start = row;
            let (end, stride) = self.band_at(row);
            let end = end.min(last);
            row = end + 1;
            Some((start, end, stride))
        })
    }
}

/// Maximum integer zoom level pre-indexed for O(1) lookup in [`TmsDef::matrix`].
const MAX_INDEXED_ZOOM: usize = 32;

/// Parse a canonical base-10 non-negative integer (`"0"`, `"1"`, ..., `"255"`) without leading
/// zeros, matching `z.to_string()` exactly in `const` contexts and without heap allocation.
const fn parse_ascii_u8(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    let mut val: u16 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b < b'0' || b > b'9' {
            return None;
        }
        val = val * 10 + (b - b'0') as u16;
        if val > u8::MAX as u16 {
            return None;
        }
        i += 1;
    }
    Some(val as u8)
}

const fn build_zoom_index(matrices: &[TileMatrixDef]) -> [Option<usize>; MAX_INDEXED_ZOOM + 1] {
    let mut index = [None; MAX_INDEXED_ZOOM + 1];
    let mut i = 0;
    while i < matrices.len() {
        if let Some(z) = parse_ascii_u8(matrices[i].id) {
            let zi = z as usize;
            if zi <= MAX_INDEXED_ZOOM && index[zi].is_none() {
                index[zi] = Some(i);
            }
        }
        i += 1;
    }
    index
}

/// OGC TileMatrixSet 2.0 definition with pre-indexed integer zoom levels.
///
/// Look up any of the 13 built-in TileMatrixSets with [`TmsDef::by_id`] (or [`lookup_tms`]).
///
/// # Axis order
///
/// All geometric methods on `TmsDef` — including [`TmsDef::tile_bounds`],
/// [`TmsDef::tile_bounds_for_matrix`], [`TmsDef::tile_at`], and [`TmsDef::tiles_covering_wgs84`] —
/// operate in `(x/lon, y/lat)` order regardless of [`Self::ordered_axes`] or [`Self::invert_axis`].
/// `ordered_axes` and `invert_axis` only govern OGC JSON serialization in [`Self::to_ogc_json`].
#[derive(Debug, Clone, Copy)]
pub struct TmsDef {
    /// Canonical TileMatrixSet identifier (e.g. `"WebMercatorQuad"`, `"WorldCRS84Quad"`).
    pub id: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// OGC CRS URI or URN.
    pub crs_uri: &'static str,
    /// EPSG code identifying the TileMatrixSet CRS.
    pub epsg: u16,
    /// OGC axis labels in CRS definition order (used for OGC JSON serialization).
    pub ordered_axes: [&'static str; 2],
    /// Whether OGC JSON `pointOfOrigin` swaps `(origin_x, origin_y)` to `[origin_y, origin_x]`.
    pub invert_axis: bool,
    /// Ordered slice of tile matrices (zoom levels) belonging to this TileMatrixSet.
    pub matrices: &'static [TileMatrixDef],
    zoom_index: [Option<usize>; MAX_INDEXED_ZOOM + 1],
}

/// Iterator over `(x, y)` tile coordinates covering a WGS84 bounding box at a fixed zoom level.
///
/// Returned by [`TmsDef::tiles_covering_wgs84`]. Handles antimeridian-crossing bounding boxes
/// via up to two disjoint horizontal column spans so tiles in the middle of the globe are not
/// yielded and no duplicate coordinates are emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileRangeIter {
    bands: std::collections::VecDeque<TileBand>,
    col: u32,
    remaining: u128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TileBand {
    first: (u32, u32),
    second: Option<(u32, u32)>,
    row: u32,
    last_row: u32,
    stride: u32,
}

impl TileRangeIter {
    fn empty() -> Self {
        Self {
            bands: Default::default(),
            col: 0,
            remaining: 0,
        }
    }

    fn from_spans(
        m: &TileMatrixDef,
        first: (u32, u32),
        second: Option<(u32, u32)>,
        row_start: u32,
        row_end: u32,
    ) -> Self {
        let mut iter = Self::empty();
        for (row, last_row, stride) in m.row_bands(row_start.into(), row_end.into()) {
            let align = |(a, b): (u32, u32)| (a - a % stride, b - b % stride);
            let mut first = align(first);
            let second = second.map(align).filter(|&(a, b)| {
                if a <= first.1 {
                    first.1 = first.1.max(b);
                    false
                } else {
                    true
                }
            });
            let count = |(a, b)| u128::from((b - a) / stride) + 1;
            iter.remaining +=
                u128::from(last_row - row + 1) * (count(first) + second.map_or(0, count));
            iter.bands.push_back(TileBand {
                first,
                second,
                row: row as u32,
                last_row: last_row as u32,
                stride,
            });
        }
        iter.col = iter.bands.front().map_or(0, |b| b.first.0);
        iter
    }
}

impl Iterator for TileRangeIter {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        let band = self.bands.front_mut()?;
        let tile = (self.col, band.row);
        self.remaining -= 1;
        if self.col == band.first.1
            && let Some((start, _)) = band.second
        {
            self.col = start;
        } else if self.col < band.second.unwrap_or(band.first).1 {
            self.col += band.stride;
        } else if band.row < band.last_row {
            band.row += 1;
            self.col = band.first.0;
        } else {
            self.bands.pop_front();
            self.col = self.bands.front().map_or(0, |b| b.first.0);
        }
        Some(tile)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match usize::try_from(self.remaining) {
            Ok(n) => (n, Some(n)),
            Err(_) => (usize::MAX, None),
        }
    }
}

impl std::iter::FusedIterator for TileRangeIter {}

// The CDB latitude bands subdivide into twice as many rows at each positive zoom.
const fn cdb_widths(rows_per_degree: u32) -> [VariableMatrixWidth; 10] {
    const fn band(scale: u32, min: u32, end: u32, coalesce: u32) -> VariableMatrixWidth {
        VariableMatrixWidth {
            min_tile_row: min * scale,
            max_tile_row: end * scale - 1,
            coalesce,
        }
    }
    [
        band(rows_per_degree, 0, 1, 12),
        band(rows_per_degree, 1, 10, 6),
        band(rows_per_degree, 10, 15, 4),
        band(rows_per_degree, 15, 20, 3),
        band(rows_per_degree, 20, 40, 2),
        band(rows_per_degree, 140, 160, 2),
        band(rows_per_degree, 160, 165, 3),
        band(rows_per_degree, 165, 170, 4),
        band(rows_per_degree, 170, 179, 6),
        band(rows_per_degree, 179, 180, 12),
    ]
}

const MATRICES_CDB1GLOBALGRID: &[TileMatrixDef] = &[
    TileMatrixDef { id: "-10", scale_denominator: 397569609.9759771_f64, cell_size: 1.0_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1, tile_height: 1, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-9", scale_denominator: 198784804.98798856_f64, cell_size: 0.5_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 2, tile_height: 2, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-8", scale_denominator: 99392402.49399428_f64, cell_size: 0.25_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 4, tile_height: 4, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-7", scale_denominator: 49696201.24699714_f64, cell_size: 0.125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 8, tile_height: 8, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-6", scale_denominator: 24848100.62349857_f64, cell_size: 0.0625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 16, tile_height: 16, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-5", scale_denominator: 12424050.311749285_f64, cell_size: 0.03125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 32, tile_height: 32, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-4", scale_denominator: 6212025.155874643_f64, cell_size: 0.015625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 64, tile_height: 64, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-3", scale_denominator: 3106012.5779373213_f64, cell_size: 0.0078125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 128, tile_height: 128, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-2", scale_denominator: 1553006.2889686606_f64, cell_size: 0.00390625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "-1", scale_denominator: 776503.1444843303_f64, cell_size: 0.001953125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 512, tile_height: 512, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "0", scale_denominator: 388251.57224216516_f64, cell_size: 0.0009765625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 360, matrix_height: 180, variable_matrix_widths: &cdb_widths(1) },
    TileMatrixDef { id: "1", scale_denominator: 194125.78612108258_f64, cell_size: 0.00048828125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 720, matrix_height: 360, variable_matrix_widths: &cdb_widths(2) },
    TileMatrixDef { id: "2", scale_denominator: 97062.89306054129_f64, cell_size: 0.000244140625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 1440, matrix_height: 720, variable_matrix_widths: &cdb_widths(4) },
    TileMatrixDef { id: "3", scale_denominator: 48531.446530270645_f64, cell_size: 0.0001220703125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 2880, matrix_height: 1440, variable_matrix_widths: &cdb_widths(8) },
    TileMatrixDef { id: "4", scale_denominator: 24265.723265135322_f64, cell_size: 6.10351562e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 5760, matrix_height: 2880, variable_matrix_widths: &cdb_widths(16) },
    TileMatrixDef { id: "5", scale_denominator: 12132.861632567661_f64, cell_size: 3.05175781e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 11520, matrix_height: 5760, variable_matrix_widths: &cdb_widths(32) },
    TileMatrixDef { id: "6", scale_denominator: 6066.430816283831_f64, cell_size: 1.52587891e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 23040, matrix_height: 11520, variable_matrix_widths: &cdb_widths(64) },
    TileMatrixDef { id: "7", scale_denominator: 3033.2154081419153_f64, cell_size: 7.6293945e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 46080, matrix_height: 23040, variable_matrix_widths: &cdb_widths(128) },
    TileMatrixDef { id: "8", scale_denominator: 1516.6077040709577_f64, cell_size: 3.8146973e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 92160, matrix_height: 46080, variable_matrix_widths: &cdb_widths(256) },
    TileMatrixDef { id: "9", scale_denominator: 758.3038520354788_f64, cell_size: 1.9073486e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 184320, matrix_height: 92160, variable_matrix_widths: &cdb_widths(512) },
    TileMatrixDef { id: "10", scale_denominator: 379.1519260177394_f64, cell_size: 9.536743e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 368640, matrix_height: 184320, variable_matrix_widths: &cdb_widths(1024) },
    TileMatrixDef { id: "11", scale_denominator: 189.5759630088697_f64, cell_size: 4.768372e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 737280, matrix_height: 368640, variable_matrix_widths: &cdb_widths(2048) },
    TileMatrixDef { id: "12", scale_denominator: 94.7879815044349_f64, cell_size: 2.384186e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 1474560, matrix_height: 737280, variable_matrix_widths: &cdb_widths(4096) },
    TileMatrixDef { id: "13", scale_denominator: 47.3939907522174_f64, cell_size: 1.192093e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 2949120, matrix_height: 1474560, variable_matrix_widths: &cdb_widths(8192) },
    TileMatrixDef { id: "14", scale_denominator: 23.6969953761087_f64, cell_size: 5.96046e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 5898240, matrix_height: 2949120, variable_matrix_widths: &cdb_widths(16384) },
    TileMatrixDef { id: "15", scale_denominator: 11.8484976880544_f64, cell_size: 2.98023e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 11796480, matrix_height: 5898240, variable_matrix_widths: &cdb_widths(32768) },
    TileMatrixDef { id: "16", scale_denominator: 5.9242488440272_f64, cell_size: 1.49012e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 23592960, matrix_height: 11796480, variable_matrix_widths: &cdb_widths(65536) },
    TileMatrixDef { id: "17", scale_denominator: 2.9621244220136_f64, cell_size: 7.4506e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 47185920, matrix_height: 23592960, variable_matrix_widths: &cdb_widths(131072) },
    TileMatrixDef { id: "18", scale_denominator: 1.4810622110068_f64, cell_size: 3.7253e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 94371840, matrix_height: 47185920, variable_matrix_widths: &cdb_widths(262144) },
    TileMatrixDef { id: "19", scale_denominator: 0.7405311055034_f64, cell_size: 1.8626e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 188743680, matrix_height: 94371840, variable_matrix_widths: &cdb_widths(524288) },
    TileMatrixDef { id: "20", scale_denominator: 0.3702655527517_f64, cell_size: 9.313e-10_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 377487360, matrix_height: 188743680, variable_matrix_widths: &cdb_widths(1048576) },
    TileMatrixDef { id: "21", scale_denominator: 0.1851327763758_f64, cell_size: 4.657e-10_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 1024, tile_height: 1024, matrix_width: 754974720, matrix_height: 377487360, variable_matrix_widths: &cdb_widths(2097152) },
];

macro_rules! fixed_width_matrices {
    ($(TileMatrixDef { $($fields:tt)* }),* $(,)?) => {
        &[$(TileMatrixDef { variable_matrix_widths: &[], $($fields)* }),*]
    };
}

const MATRICES_CANADIANNAD83_LCC: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 145000000.0_f64, cell_size: 38364.6600626534_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 5, matrix_height: 5 },
    TileMatrixDef { id: "1", scale_denominator: 85000000.0_f64, cell_size: 22489.6283125899_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "2", scale_denominator: 50000000.0_f64, cell_size: 13229.1931250529_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 13, matrix_height: 14 },
    TileMatrixDef { id: "3", scale_denominator: 30000000.0_f64, cell_size: 7937.51587503175_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 21, matrix_height: 22 },
    TileMatrixDef { id: "4", scale_denominator: 17500000.0_f64, cell_size: 4630.21759376852_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 36, matrix_height: 38 },
    TileMatrixDef { id: "5", scale_denominator: 10000000.0_f64, cell_size: 2645.83862501058_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 62, matrix_height: 66 },
    TileMatrixDef { id: "6", scale_denominator: 6000000.0_f64, cell_size: 1587.50317500635_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 103, matrix_height: 110 },
    TileMatrixDef { id: "7", scale_denominator: 3500000.0_f64, cell_size: 926.043518753704_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 177, matrix_height: 188 },
    TileMatrixDef { id: "8", scale_denominator: 2000000.0_f64, cell_size: 529.167725002116_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 309, matrix_height: 329 },
    TileMatrixDef { id: "9", scale_denominator: 1200000.0_f64, cell_size: 317.50063500127_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 515, matrix_height: 548 },
    TileMatrixDef { id: "10", scale_denominator: 700000.0_f64, cell_size: 185.20870375074_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 882, matrix_height: 938 },
    TileMatrixDef { id: "11", scale_denominator: 420000.0_f64, cell_size: 111.125222250444_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1470, matrix_height: 1563 },
    TileMatrixDef { id: "12", scale_denominator: 250000.0_f64, cell_size: 66.1459656252646_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2469, matrix_height: 2626 },
    TileMatrixDef { id: "13", scale_denominator: 145000.0_f64, cell_size: 38.3646600626534_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4257, matrix_height: 4528 },
    TileMatrixDef { id: "14", scale_denominator: 85000.0_f64, cell_size: 22.4896283125899_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 7262, matrix_height: 7723 },
    TileMatrixDef { id: "15", scale_denominator: 50000.0_f64, cell_size: 13.2291931250529_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 12344, matrix_height: 13130 },
    TileMatrixDef { id: "16", scale_denominator: 30000.0_f64, cell_size: 7.93751587503175_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 20574, matrix_height: 21882 },
    TileMatrixDef { id: "17", scale_denominator: 17500.0_f64, cell_size: 4.63021759376852_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 35269, matrix_height: 37512 },
    TileMatrixDef { id: "18", scale_denominator: 10000.0_f64, cell_size: 2.64583862501058_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 61720, matrix_height: 65646 },
    TileMatrixDef { id: "19", scale_denominator: 6000.0_f64, cell_size: 1.58750317500635_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 102866, matrix_height: 109409 },
    TileMatrixDef { id: "20", scale_denominator: 3500.0_f64, cell_size: 0.926043518753704_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 176341, matrix_height: 187558 },
    TileMatrixDef { id: "21", scale_denominator: 2000.0_f64, cell_size: 0.529167725002116_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 308596, matrix_height: 328227 },
    TileMatrixDef { id: "22", scale_denominator: 1200.0_f64, cell_size: 0.31750063500127_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 514327, matrix_height: 547044 },
    TileMatrixDef { id: "23", scale_denominator: 700.0_f64, cell_size: 0.18520870375074_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 881703, matrix_height: 937790 },
    TileMatrixDef { id: "24", scale_denominator: 420.0_f64, cell_size: 0.111125222250444_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1469505, matrix_height: 1562983 },
    TileMatrixDef { id: "25", scale_denominator: 250.0_f64, cell_size: 0.0661459656252645_f64, origin_x: -34655800.0_f64, origin_y: 39310000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2468768, matrix_height: 2625811 },
];

const MATRICES_EUROPEANETRS89_LAEAQUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 62779017.8571428_f64, cell_size: 17578.125_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 31389508.9285714_f64, cell_size: 8789.0625_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 15694754.4642857_f64, cell_size: 4394.53125_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 7847377.23214285_f64, cell_size: 2197.265625_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 3923688.61607142_f64, cell_size: 1098.6328125_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 1961844.30803571_f64, cell_size: 549.31640625_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 980922.154017857_f64, cell_size: 274.658203125_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 490461.077008928_f64, cell_size: 137.3291015625_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 245230.538504464_f64, cell_size: 68.6645507812_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 122615.269252232_f64, cell_size: 34.3322753906_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 61307.634626116_f64, cell_size: 17.1661376953_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 30653.817313058_f64, cell_size: 8.5830688477_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 15326.908656529_f64, cell_size: 4.2915344238_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 7663.45432826451_f64, cell_size: 2.1457672119_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 3831.72716413225_f64, cell_size: 1.072883606_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 1915.86358206612_f64, cell_size: 0.536441803_f64, origin_x: 2000000.0_f64, origin_y: 5500000.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
];

const MATRICES_GNOSISGLOBALGRID: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 139770566.00717944_f64, cell_size: 0.3515625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 2 },
    TileMatrixDef { id: "1", scale_denominator: 69885283.00358972_f64, cell_size: 0.17578125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 4 },
    TileMatrixDef { id: "2", scale_denominator: 34942641.50179486_f64, cell_size: 0.087890625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 8 },
    TileMatrixDef { id: "3", scale_denominator: 17471320.75089743_f64, cell_size: 0.0439453125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 16 },
    TileMatrixDef { id: "4", scale_denominator: 8735660.375448715_f64, cell_size: 0.02197265625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 32 },
    TileMatrixDef { id: "5", scale_denominator: 4367830.1877243575_f64, cell_size: 0.010986328125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 64 },
    TileMatrixDef { id: "6", scale_denominator: 2183915.0938621787_f64, cell_size: 0.0054931640625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 128 },
    TileMatrixDef { id: "7", scale_denominator: 1091957.5469310894_f64, cell_size: 0.0027465820312_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 256 },
    TileMatrixDef { id: "8", scale_denominator: 545978.7734655447_f64, cell_size: 0.0013732910156_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 512 },
    TileMatrixDef { id: "9", scale_denominator: 272989.38673277234_f64, cell_size: 0.0006866455078_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 1024 },
    TileMatrixDef { id: "10", scale_denominator: 136494.69336638617_f64, cell_size: 0.0003433227539_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 2048 },
    TileMatrixDef { id: "11", scale_denominator: 68247.34668319309_f64, cell_size: 0.000171661377_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 4096 },
    TileMatrixDef { id: "12", scale_denominator: 34123.67334159654_f64, cell_size: 8.58306885e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 8192 },
    TileMatrixDef { id: "13", scale_denominator: 17061.83667079827_f64, cell_size: 4.29153442e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 16384 },
    TileMatrixDef { id: "14", scale_denominator: 8530.918335399136_f64, cell_size: 2.14576721e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 32768 },
    TileMatrixDef { id: "15", scale_denominator: 4265.459167699568_f64, cell_size: 1.07288361e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 65536 },
    TileMatrixDef { id: "16", scale_denominator: 2132.729583849784_f64, cell_size: 5.364418e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 131072 },
    TileMatrixDef { id: "17", scale_denominator: 1066.364791924892_f64, cell_size: 2.682209e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 262144 },
    TileMatrixDef { id: "18", scale_denominator: 533.182395962446_f64, cell_size: 1.3411045e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 524288 },
    TileMatrixDef { id: "19", scale_denominator: 266.591197981223_f64, cell_size: 6.705523e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 1048576 },
    TileMatrixDef { id: "20", scale_denominator: 133.2955989906115_f64, cell_size: 3.352761e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 2097152 },
    TileMatrixDef { id: "21", scale_denominator: 66.6477994953057_f64, cell_size: 1.676381e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 4194304 },
    TileMatrixDef { id: "22", scale_denominator: 33.3238997476529_f64, cell_size: 8.3819e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 8388608 },
    TileMatrixDef { id: "23", scale_denominator: 16.6619498738264_f64, cell_size: 4.19095e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 33554432, matrix_height: 16777216 },
    TileMatrixDef { id: "24", scale_denominator: 8.3309749369132_f64, cell_size: 2.09548e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 67108864, matrix_height: 33554432 },
    TileMatrixDef { id: "25", scale_denominator: 4.1654874684566_f64, cell_size: 1.04774e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 134217728, matrix_height: 67108864 },
    TileMatrixDef { id: "26", scale_denominator: 2.0827437342283_f64, cell_size: 5.2387e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 268435456, matrix_height: 134217728 },
    TileMatrixDef { id: "27", scale_denominator: 1.0413718671142_f64, cell_size: 2.6193e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 536870912, matrix_height: 268435456 },
    TileMatrixDef { id: "28", scale_denominator: 0.5206859335571_f64, cell_size: 1.3097e-09_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1073741824, matrix_height: 536870912 },
];

const MATRICES_LINZANTARTICAMAPTILEGRID: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 409600000.0_f64, cell_size: 114687.99999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 204800000.0_f64, cell_size: 57343.99999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "2", scale_denominator: 102400000.0_f64, cell_size: 28671.999999999996_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "3", scale_denominator: 51200000.0_f64, cell_size: 14335.999999999998_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "4", scale_denominator: 25600000.0_f64, cell_size: 7167.999999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 7, matrix_height: 7 },
    TileMatrixDef { id: "5", scale_denominator: 12800000.0_f64, cell_size: 3583.9999999999995_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 13, matrix_height: 13 },
    TileMatrixDef { id: "6", scale_denominator: 6400000.0_f64, cell_size: 1791.9999999999998_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 26, matrix_height: 26 },
    TileMatrixDef { id: "7", scale_denominator: 3200000.0_f64, cell_size: 895.9999999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 52, matrix_height: 52 },
    TileMatrixDef { id: "8", scale_denominator: 1600000.0_f64, cell_size: 447.99999999999994_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 104, matrix_height: 104 },
    TileMatrixDef { id: "9", scale_denominator: 800000.0_f64, cell_size: 223.99999999999997_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 207, matrix_height: 207 },
    TileMatrixDef { id: "10", scale_denominator: 400000.0_f64, cell_size: 111.99999999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 413, matrix_height: 413 },
    TileMatrixDef { id: "11", scale_denominator: 200000.0_f64, cell_size: 55.99999999999999_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 826, matrix_height: 826 },
    TileMatrixDef { id: "12", scale_denominator: 100000.0_f64, cell_size: 27.999999999999996_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 1652, matrix_height: 1652 },
    TileMatrixDef { id: "13", scale_denominator: 50000.0_f64, cell_size: 13.999999999999998_f64, origin_x: -918457.73_f64, origin_y: 6918457.73_f64, tile_width: 256, tile_height: 256, matrix_width: 3303, matrix_height: 3303 },
];

const MATRICES_NZTM2000QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 139770566.007179_f64, cell_size: 39135.75848201011_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 69885283.0035895_f64, cell_size: 19567.879241005056_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 34942641.50179475_f64, cell_size: 9783.939620502528_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 17471320.750897374_f64, cell_size: 4891.969810251264_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 8735660.375448687_f64, cell_size: 2445.984905125632_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 4367830.1877243435_f64, cell_size: 1222.992452562816_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 2183915.0938621718_f64, cell_size: 611.496226281408_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 1091957.5469310859_f64, cell_size: 305.748113140704_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 545978.7734655429_f64, cell_size: 152.874056570352_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 272989.38673277147_f64, cell_size: 76.437028285176_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 136494.69336638573_f64, cell_size: 38.218514142588_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 68247.34668319287_f64, cell_size: 19.109257071294_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 34123.67334159643_f64, cell_size: 9.554628535647_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 17061.836670798217_f64, cell_size: 4.7773142678235_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 8530.918335399108_f64, cell_size: 2.38865713391175_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 4265.459167699554_f64, cell_size: 1.194328566955875_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 2132.729583849777_f64, cell_size: 0.5971642834779375_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 1066.3647919248886_f64, cell_size: 0.29858214173896874_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 533.1823959624443_f64, cell_size: 0.14929107086948437_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 266.59119798122214_f64, cell_size: 0.07464553543474219_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 133.29559899061107_f64, cell_size: 0.03732276771737109_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 66.64779949530553_f64, cell_size: 0.018661383858685546_f64, origin_x: -3260586.7284_f64, origin_y: 10438190.1652_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 2097152 },
];

const MATRICES_UPSANTARCTICWGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 458726544.4_f64, cell_size: 128443.4324_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 229363272.2_f64, cell_size: 64221.71621_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 114681636.1_f64, cell_size: 32110.85811_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 57340818.05_f64, cell_size: 16055.42905_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 28670409.02_f64, cell_size: 8027.714526_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 14335204.51_f64, cell_size: 4013.857263_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 7167602.256_f64, cell_size: 2006.928632_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 3583801.128_f64, cell_size: 1003.464316_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 1791900.564_f64, cell_size: 501.7321579_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 895950.282_f64, cell_size: 250.866079_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 447975.141_f64, cell_size: 125.4330395_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 223987.5705_f64, cell_size: 62.71651974_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 111993.7852_f64, cell_size: 31.35825987_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 55996.89262_f64, cell_size: 15.67912993_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 27998.44631_f64, cell_size: 7.839564967_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 13999.22316_f64, cell_size: 3.919782484_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 6999.611578_f64, cell_size: 1.959891242_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 3499.805789_f64, cell_size: 0.979945621_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 1749.902894_f64, cell_size: 0.48997281_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 874.9514472_f64, cell_size: 0.244986405_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 437.4757236_f64, cell_size: 0.122493203_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 218.7378618_f64, cell_size: 0.061246601_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 109.3689309_f64, cell_size: 0.030623301_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 54.68446545_f64, cell_size: 0.01531165_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 8388608 },
    TileMatrixDef { id: "24", scale_denominator: 27.34223273_f64, cell_size: 0.007655825_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 16777216 },
];

const MATRICES_UPSARCTICWGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 458726544.4_f64, cell_size: 128443.4324_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 229363272.2_f64, cell_size: 64221.71621_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 114681636.1_f64, cell_size: 32110.85811_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 57340818.05_f64, cell_size: 16055.42905_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 28670409.02_f64, cell_size: 8027.714526_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 14335204.51_f64, cell_size: 4013.857263_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 7167602.256_f64, cell_size: 2006.928632_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 3583801.128_f64, cell_size: 1003.464316_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 1791900.564_f64, cell_size: 501.7321579_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 895950.282_f64, cell_size: 250.866079_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 447975.141_f64, cell_size: 125.4330395_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 223987.5705_f64, cell_size: 62.71651974_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 111993.7852_f64, cell_size: 31.35825987_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 55996.89262_f64, cell_size: 15.67912993_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 27998.44631_f64, cell_size: 7.839564967_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 13999.22316_f64, cell_size: 3.919782484_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 6999.611578_f64, cell_size: 1.959891242_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 3499.805789_f64, cell_size: 0.979945621_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 1749.902894_f64, cell_size: 0.48997281_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 874.9514472_f64, cell_size: 0.244986405_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 437.4757236_f64, cell_size: 0.122493203_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 218.7378618_f64, cell_size: 0.061246601_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 109.3689309_f64, cell_size: 0.030623301_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 54.68446545_f64, cell_size: 0.01531165_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 8388608 },
    TileMatrixDef { id: "24", scale_denominator: 27.34223273_f64, cell_size: 0.007655825_f64, origin_x: -14440759.350252_f64, origin_y: 18440759.350252_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 16777216 },
];

const MATRICES_UTM31WGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "1", scale_denominator: 279072704.500914_f64, cell_size: 78140.3572602559_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 139536352.250457_f64, cell_size: 39070.178630128_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 69768176.1252285_f64, cell_size: 19535.089315064_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 34884088.0626143_f64, cell_size: 9767.5446575319_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 17442044.0313071_f64, cell_size: 4883.772328766_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 8721022.01565356_f64, cell_size: 2441.886164383_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 4360511.00782678_f64, cell_size: 1220.9430821915_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 2180255.50391339_f64, cell_size: 610.471541095749_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 1090127.7519567_f64, cell_size: 305.235770547875_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 545063.875978348_f64, cell_size: 152.617885273937_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 272531.937989174_f64, cell_size: 76.3089426369687_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 136265.968994587_f64, cell_size: 38.1544713184843_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 68132.9844972935_f64, cell_size: 19.0772356592422_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 34066.4922486467_f64, cell_size: 9.53861782962109_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 17033.2461243234_f64, cell_size: 4.76930891481054_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 8516.62306216168_f64, cell_size: 2.38465445740527_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 4258.31153108084_f64, cell_size: 1.19232722870264_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 2129.15576554042_f64, cell_size: 0.596163614351318_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 1064.57788277021_f64, cell_size: 0.298081807175659_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 532.288941385105_f64, cell_size: 0.149040903587829_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 266.144470692553_f64, cell_size: 0.0745204517939147_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 133.072235346276_f64, cell_size: 0.0372602258969574_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 66.5361176731382_f64, cell_size: 0.0186301129484787_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 8388608 },
    TileMatrixDef { id: "24", scale_denominator: 33.2680588365691_f64, cell_size: 0.00931505647423934_f64, origin_x: -9501965.72931276_f64, origin_y: 20003931.4586255_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 16777216 },
];

const MATRICES_WGS1984QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 279541132.014358_f64, cell_size: 0.703125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 139770566.007179_f64, cell_size: 0.3515625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 69885283.0035897_f64, cell_size: 0.17578125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 34942641.5017948_f64, cell_size: 0.087890625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 17471320.7508974_f64, cell_size: 0.0439453125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 8735660.37544871_f64, cell_size: 0.02197265625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 4367830.18772435_f64, cell_size: 0.010986328125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 2183915.09386217_f64, cell_size: 0.0054931640625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 1091957.54693108_f64, cell_size: 0.00274658203125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 545978.773465544_f64, cell_size: 0.001373291015625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 272989.386732772_f64, cell_size: 0.0006866455078125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 136494.693366386_f64, cell_size: 0.00034332275390625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 68247.346683193_f64, cell_size: 0.000171661376953125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 34123.6733415964_f64, cell_size: 8.58306884765625e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 17061.8366707982_f64, cell_size: 4.29153442382812e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 8530.91833539913_f64, cell_size: 2.14576721191406e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 4265.45916769956_f64, cell_size: 1.07288360595703e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 2132.72958384978_f64, cell_size: 5.36441802978515e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 1066.36479192489_f64, cell_size: 2.68220901489258e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 533.182395962445_f64, cell_size: 1.34110450744629e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 266.591197981222_f64, cell_size: 6.7055225372314e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 133.295598990611_f64, cell_size: 3.3527612686157e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 66.6477994953056_f64, cell_size: 1.6763806343079e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 33.3238997476528_f64, cell_size: 8.381903171539e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 8388608 },
];

const MATRICES_WEBMERCATORQUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 559082264.0287178_f64, cell_size: 156543.03392804097_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 279541132.0143589_f64, cell_size: 78271.51696402048_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 139770566.00717944_f64, cell_size: 39135.75848201024_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 69885283.00358972_f64, cell_size: 19567.87924100512_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 34942641.50179486_f64, cell_size: 9783.93962050256_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 17471320.75089743_f64, cell_size: 4891.96981025128_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 8735660.375448715_f64, cell_size: 2445.98490512564_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 4367830.1877243575_f64, cell_size: 1222.99245256282_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 2183915.0938621787_f64, cell_size: 611.49622628141_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 1091957.5469310894_f64, cell_size: 305.748113140705_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 545978.7734655447_f64, cell_size: 152.8740565703525_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 272989.38673277234_f64, cell_size: 76.43702828517625_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 136494.69336638617_f64, cell_size: 38.21851414258813_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 68247.34668319309_f64, cell_size: 19.109257071294063_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 34123.67334159654_f64, cell_size: 9.554628535647032_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 17061.83667079827_f64, cell_size: 4.777314267823516_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 8530.918335399136_f64, cell_size: 2.388657133911758_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 4265.459167699568_f64, cell_size: 1.194328566955879_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 2132.729583849784_f64, cell_size: 0.5971642834779395_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 1066.364791924892_f64, cell_size: 0.29858214173896974_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 533.182395962446_f64, cell_size: 0.14929107086948487_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 266.591197981223_f64, cell_size: 0.07464553543474244_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 133.2955989906115_f64, cell_size: 0.03732276771737122_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 66.64779949530575_f64, cell_size: 0.01866138385868561_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 8388608 },
    TileMatrixDef { id: "24", scale_denominator: 33.323899747652874_f64, cell_size: 0.009330691929342804_f64, origin_x: -20037508.342789244_f64, origin_y: 20037508.342789244_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 16777216 },
];

const MATRICES_WORLDCRS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 279541132.014358_f64, cell_size: 0.703125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 139770566.007179_f64, cell_size: 0.3515625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 69885283.0035897_f64, cell_size: 0.17578125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 34942641.5017948_f64, cell_size: 0.087890625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 17471320.7508974_f64, cell_size: 0.0439453125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 8735660.37544871_f64, cell_size: 0.02197265625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 4367830.18772435_f64, cell_size: 0.010986328125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 2183915.09386217_f64, cell_size: 0.0054931640625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 1091957.54693108_f64, cell_size: 0.00274658203125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 545978.773465544_f64, cell_size: 0.001373291015625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 272989.386732772_f64, cell_size: 0.0006866455078125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 136494.693366386_f64, cell_size: 0.00034332275390625_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 68247.346683193_f64, cell_size: 0.000171661376953125_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 34123.6733415964_f64, cell_size: 8.58306884765625e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 17061.8366707982_f64, cell_size: 4.29153442382812e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 8530.91833539913_f64, cell_size: 2.14576721191406e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 4265.45916769956_f64, cell_size: 1.07288360595703e-05_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 2132.72958384978_f64, cell_size: 5.36441802978515e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 1066.36479192489_f64, cell_size: 2.68220901489258e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 533.182395962445_f64, cell_size: 1.34110450744629e-06_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 266.591197981222_f64, cell_size: 6.7055225372314e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 133.295598990611_f64, cell_size: 3.3527612686157e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 66.6477994953056_f64, cell_size: 1.6763806343079e-07_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 33.3238997476528_f64, cell_size: 8.381903171539e-08_f64, origin_x: -180.0_f64, origin_y: 90.0_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 8388608 },
];

const MATRICES_WORLDMERCATORWGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef { id: "0", scale_denominator: 559082264.028717_f64, cell_size: 156543.033928041_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 1, matrix_height: 1 },
    TileMatrixDef { id: "1", scale_denominator: 279541132.014358_f64, cell_size: 78271.5169640204_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 2, matrix_height: 2 },
    TileMatrixDef { id: "2", scale_denominator: 139770566.007179_f64, cell_size: 39135.7584820102_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 4, matrix_height: 4 },
    TileMatrixDef { id: "3", scale_denominator: 69885283.0035897_f64, cell_size: 19567.8792410051_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 8, matrix_height: 8 },
    TileMatrixDef { id: "4", scale_denominator: 34942641.5017948_f64, cell_size: 9783.93962050256_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 16, matrix_height: 16 },
    TileMatrixDef { id: "5", scale_denominator: 17471320.7508974_f64, cell_size: 4891.96981025128_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 32, matrix_height: 32 },
    TileMatrixDef { id: "6", scale_denominator: 8735660.37544871_f64, cell_size: 2445.98490512564_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 64, matrix_height: 64 },
    TileMatrixDef { id: "7", scale_denominator: 4367830.18772435_f64, cell_size: 1222.99245256282_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 128, matrix_height: 128 },
    TileMatrixDef { id: "8", scale_denominator: 2183915.09386217_f64, cell_size: 611.49622628141_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 256, matrix_height: 256 },
    TileMatrixDef { id: "9", scale_denominator: 1091957.54693108_f64, cell_size: 305.748113140704_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 512, matrix_height: 512 },
    TileMatrixDef { id: "10", scale_denominator: 545978.773465544_f64, cell_size: 152.874056570352_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 1024, matrix_height: 1024 },
    TileMatrixDef { id: "11", scale_denominator: 272989.386732772_f64, cell_size: 76.4370282851762_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 2048, matrix_height: 2048 },
    TileMatrixDef { id: "12", scale_denominator: 136494.693366386_f64, cell_size: 38.2185141425881_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 4096, matrix_height: 4096 },
    TileMatrixDef { id: "13", scale_denominator: 68247.346683193_f64, cell_size: 19.109257071294_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 8192, matrix_height: 8192 },
    TileMatrixDef { id: "14", scale_denominator: 34123.6733415964_f64, cell_size: 9.55462853564703_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 16384, matrix_height: 16384 },
    TileMatrixDef { id: "15", scale_denominator: 17061.8366707982_f64, cell_size: 4.77731426782351_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 32768, matrix_height: 32768 },
    TileMatrixDef { id: "16", scale_denominator: 8530.91833539913_f64, cell_size: 2.38865713391175_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 65536, matrix_height: 65536 },
    TileMatrixDef { id: "17", scale_denominator: 4265.45916769956_f64, cell_size: 1.19432856695587_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 131072, matrix_height: 131072 },
    TileMatrixDef { id: "18", scale_denominator: 2132.72958384978_f64, cell_size: 0.597164283477939_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 262144, matrix_height: 262144 },
    TileMatrixDef { id: "19", scale_denominator: 1066.36479192489_f64, cell_size: 0.29858214173897_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 524288, matrix_height: 524288 },
    TileMatrixDef { id: "20", scale_denominator: 533.182395962445_f64, cell_size: 0.149291070869485_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 1048576, matrix_height: 1048576 },
    TileMatrixDef { id: "21", scale_denominator: 266.591197981222_f64, cell_size: 0.0746455354347424_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 2097152, matrix_height: 2097152 },
    TileMatrixDef { id: "22", scale_denominator: 133.295598990611_f64, cell_size: 0.0373227677173712_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 4194304, matrix_height: 4194304 },
    TileMatrixDef { id: "23", scale_denominator: 66.6477994953056_f64, cell_size: 0.0186613838586856_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 8388608, matrix_height: 8388608 },
    TileMatrixDef { id: "24", scale_denominator: 33.3238997476528_f64, cell_size: 0.0093306919293428_f64, origin_x: -20037508.3427892_f64, origin_y: 20037508.3427892_f64, tile_width: 256, tile_height: 256, matrix_width: 16777216, matrix_height: 16777216 },
];

/// All 13 built-in OGC TileMatrixSet 2.0 definitions.
pub const ALL_TMS: &[TmsDef] = &[
    TmsDef::new("CDB1GlobalGrid", "CDB 1 Global Grid", "http://www.opengis.net/def/crs/EPSG/0/4326", 4326, ["Lat", "Lon"], true, MATRICES_CDB1GLOBALGRID),
    TmsDef::new("CanadianNAD83_LCC", "Lambert conformal conic NAD83 for Canada", "http://www.opengis.net/def/crs/EPSG/0/3978", 3978, ["E", "N"], false, MATRICES_CANADIANNAD83_LCC),
    TmsDef::new("EuropeanETRS89_LAEAQuad", "Lambert Azimuthal Equal Area ETRS89 for Europe", "http://www.opengis.net/def/crs/EPSG/0/3035", 3035, ["Y", "X"], true, MATRICES_EUROPEANETRS89_LAEAQUAD),
    TmsDef::new("GNOSISGlobalGrid", "GNOSIS Global Grid", "http://www.opengis.net/def/crs/EPSG/0/4326", 4326, ["Lat", "Lon"], true, MATRICES_GNOSISGLOBALGRID),
    TmsDef::new("LINZAntarticaMapTilegrid", "LINZ Antarctic Map Tile Grid (Ross Sea Region)", "urn:ogc:def:crs:EPSG::5482", 5482, ["Y", "X"], true, MATRICES_LINZANTARTICAMAPTILEGRID),
    TmsDef::new("NZTM2000Quad", "LINZ NZTM2000Quad Map Tile Grid", "urn:ogc:def:crs:EPSG::2193", 2193, ["Y", "X"], true, MATRICES_NZTM2000QUAD),
    TmsDef::new("UPSAntarcticWGS84Quad", "Universal Polar Stereographic WGS 84 Quad for Antarctic", "http://www.opengis.net/def/crs/EPSG/0/5042", 5042, ["E", "N"], false, MATRICES_UPSANTARCTICWGS84QUAD),
    TmsDef::new("UPSArcticWGS84Quad", "Universal Polar Stereographic WGS 84 Quad for Arctic", "http://www.opengis.net/def/crs/EPSG/0/5041", 5041, ["E", "N"], false, MATRICES_UPSARCTICWGS84QUAD),
    TmsDef::new("UTM31WGS84Quad", "Universal Transverse Mercator Zone 31 WGS84 Quad", "http://www.opengis.net/def/crs/EPSG/0/32631", 32631, ["E", "N"], false, MATRICES_UTM31WGS84QUAD),
    TmsDef::new("WGS1984Quad", "EPSG:4326 for the World", "http://www.opengis.net/def/crs/EPSG/0/4326", 4326, ["Lat", "Lon"], true, MATRICES_WGS1984QUAD),
    TmsDef::new("WebMercatorQuad", "Google Maps Compatible for the World", "http://www.opengis.net/def/crs/EPSG/0/3857", 3857, ["X", "Y"], false, MATRICES_WEBMERCATORQUAD),
    TmsDef::new("WorldCRS84Quad", "CRS84 for the World", "http://www.opengis.net/def/crs/OGC/1.3/CRS84", 4326, ["Lon", "Lat"], false, MATRICES_WORLDCRS84QUAD),
    TmsDef::new("WorldMercatorWGS84Quad", "World Mercator WGS84 (ellipsoid)", "http://www.opengis.net/def/crs/EPSG/0/3395", 3395, ["E", "N"], false, MATRICES_WORLDMERCATORWGS84QUAD),
];

/// Look up a built-in OGC TileMatrixSet by its canonical identifier, returning `None` if unknown.
pub fn lookup_tms(id: &str) -> Option<&'static TmsDef> {
    ALL_TMS.iter().find(|t| t.id == id)
}

/// Look up an OGC TileMatrixSet by its canonical identifier, returning
/// [`TmsError::UnknownTileMatrixSet`] when `id` is not registered.
pub fn lookup_tms_or_err(id: &str) -> Result<&'static TmsDef, TmsError> {
    lookup_tms(id).ok_or_else(|| TmsError::UnknownTileMatrixSet(id.to_string()))
}

/// Compute the upper-left corner and spatial span `(origin_x, origin_y, span_x, span_y)` of
/// tile `(x, y)` in `m` in the TMS's native `(easting/lon, northing/lat)` CRS.
///
/// Coalesced columns share the footprint of the first column in their group.
/// Returns `None` if `(x, y)` lies outside `0..m.matrix_width × 0..m.matrix_height`.
#[inline]
pub fn tile_origin_span(m: &TileMatrixDef, x: u32, y: u32) -> Option<(f64, f64, f64, f64)> {
    if (x as u64) >= m.matrix_width || (y as u64) >= m.matrix_height {
        return None;
    }
    let span_x = m.cell_size * (m.tile_width as f64);
    let span_y = m.cell_size * (m.tile_height as f64);
    let (_, stride) = m.band_at(y.into());
    let origin_x = m.origin_x + f64::from(x - x % stride) * span_x;
    let origin_y = m.origin_y - (y as f64) * span_y;
    Some((origin_x, origin_y, span_x * f64::from(stride), span_y))
}

// West-to-east intervals, returned in ascending canonical longitude order.
fn longitude_spans(w: f64, e: f64) -> [Option<(f64, f64)>; 2] {
    if e - w >= 360.0 {
        return [Some((-180.0, 180.0)), None];
    }
    let wrap = |lon: f64| {
        let lon = lon % 360.0;
        if lon > 180.0 {
            lon - 360.0
        } else if lon < -180.0 {
            lon + 360.0
        } else {
            lon
        }
    };
    let (mut west, mut east) = (wrap(w), wrap(e));
    if west.abs() == 180.0 && east.abs() == 180.0 {
        east = west;
    } else if west == 180.0 {
        west = -180.0;
    } else if east == -180.0 {
        east = 180.0;
    }
    if west > east {
        [Some((-180.0, east)), Some((west, 180.0))]
    } else {
        [Some((west, east)), None]
    }
}

fn latitude_limit(crs: &CrsModel) -> f64 {
    match crs {
        CrsModel::Epsg3857 => cogzilla_proj::WEB_MERCATOR_MAX_LAT,
        // Inverse ellipsoidal Mercator at northing pi * WGS84 semi-major axis.
        CrsModel::WorldMercator => 85.084_059_050_110_45,
        _ => 90.0,
    }
}

fn projected_bounds(crs: &CrsModel, [w, s, e, n]: [f64; 4], tile_span: f64) -> Option<[f64; 4]> {
    let corners = [(w, s), (e, s), (e, n), (w, n)];
    let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
    if let CrsModel::PolarStereographic(ps) = crs {
        // Parallels are circular arcs. Their x/y extrema are quarter turns from lon0.
        let lon0 = ps.lon0.to_degrees();
        let start = ((w - lon0) / 90.0).ceil() as i32;
        let end = ((e - lon0) / 90.0).floor() as i32;
        let meridians = (start..=end).map(|k| lon0 + 90.0 * f64::from(k));
        for lon in [w, e].into_iter().chain(meridians) {
            for lat in [s, n] {
                acc.push_point(Some(crs.from_lonlat_deg(lon, lat)));
            }
            if !acc.all_ok {
                acc.push_point(Some(crs.from_lonlat_deg(lon, s.midpoint(n))));
            }
        }
        if !acc.is_valid() {
            return None;
        }
        let mut bounds = acc.bounds();
        if !acc.all_ok {
            // At the opposite pole the outer radius is unbounded. Extend only
            // the sides facing away from the projection origin.
            for (i, origin) in [ps.false_easting, ps.false_northing]
                .into_iter()
                .enumerate()
            {
                if bounds[i] < origin {
                    bounds[i] = f64::NEG_INFINITY;
                }
                if bounds[i + 2] > origin {
                    bounds[i + 2] = f64::INFINITY;
                }
            }
        }
        return Some(bounds);
    }
    for (lon, lat) in corners {
        acc.push_point(Some(crs.from_lonlat_deg(lon, lat)));
    }
    if !matches!(
        crs,
        CrsModel::Geographic | CrsModel::Epsg3857 | CrsModel::WorldMercator
    ) {
        // Refine until the projected midpoint deviates from its chord by at most
        // 1/256 of a tile. Pad by the measured deviation between samples.
        let (mut pad_x, mut pad_y) = (0.0_f64, 0.0_f64);
        for i in 0..4 {
            let (x0, y0) = corners[i];
            let (x1, y1) = corners[(i + 1) % 4];
            let sample = |t: f64| crs.from_lonlat_deg(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
            let mut steps = 8;
            loop {
                let mut prev = sample(0.0);
                let (mut err_x, mut err_y) = (0.0_f64, 0.0_f64);
                for j in 1..=steps {
                    let mid = sample((f64::from(j) - 0.5) / f64::from(steps));
                    let next = sample(f64::from(j) / f64::from(steps));
                    acc.push_point(Some(mid));
                    acc.push_point(Some(next));
                    err_x = err_x.max((mid.0 - prev.0.midpoint(next.0)).abs());
                    err_y = err_y.max((mid.1 - prev.1.midpoint(next.1)).abs());
                    prev = next;
                }
                if !acc.all_ok || err_x.max(err_y) <= tile_span / 256.0 {
                    pad_x = pad_x.max(err_x);
                    pad_y = pad_y.max(err_y);
                    break;
                }
                // An unresolved edge or a projection singularity can span the grid.
                if steps == 4096 {
                    if !err_x.is_finite() || !err_y.is_finite() || err_x.max(err_y) > tile_span {
                        acc.all_ok = false;
                    } else {
                        pad_x = pad_x.max(err_x);
                        pad_y = pad_y.max(err_y);
                    }
                    break;
                }
                steps *= 2;
            }
        }
        acc.min_x -= pad_x;
        acc.max_x += pad_x;
        acc.min_y -= pad_y;
        acc.max_y += pad_y;
    }
    Some(if acc.all_ok {
        acc.bounds()
    } else {
        [
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        ]
    })
}

type TileLimits = (u64, u64, u64, u64);

impl TmsDef {
    fn coverage(
        &self,
        m: &TileMatrixDef,
        crs: &CrsModel,
        [w, s, e, n]: [f64; 4],
        clamp_to_grid: bool,
    ) -> [Option<TileLimits>; 2] {
        let sx = m.cell_size * f64::from(m.tile_width);
        let sy = m.cell_size * f64::from(m.tile_height);
        let limit = latitude_limit(crs);
        if !sx.is_finite()
            || !sy.is_finite()
            || sx <= 0.0
            || sy <= 0.0
            || (!clamp_to_grid && (s > limit || n < -limit))
        {
            return [None, None];
        }
        let s = s.clamp(-limit, limit);
        let n = n.clamp(-limit, limit);
        let global = matches!(
            self.id,
            "WorldCRS84Quad"
                | "WGS1984Quad"
                | "GNOSISGlobalGrid"
                | "CDB1GlobalGrid"
                | "WebMercatorQuad"
                | "WorldMercatorWGS84Quad"
        );
        // Published cell sizes are rounded. The known eastern and southern world
        // edges still coincide with the outer edge of the last nominal tile.
        let col = |x, lon| {
            if global && lon == 180.0 {
                m.matrix_width as f64
            } else {
                (x - m.origin_x) / sx
            }
        };
        let row = |y, lat| {
            if global && lat == -limit {
                m.matrix_height as f64
            } else {
                (m.origin_y - y) / sy
            }
        };
        let indices = |lo: f64, hi: f64, count: u64| {
            let end = count.saturating_sub(1);
            let first = (lo.floor() as u64).min(end);
            // Half-open maximum, except for point and line requests.
            let last = ((hi - 1e-9).floor() as u64).clamp(first, end);
            (first, last)
        };
        longitude_spans(w, e).map(|span| {
            let (west, east) = span?;
            let [left, bottom, right, top] = if west == east && s == n {
                let (x, y) = crs.from_lonlat_deg(west, s);
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                [x, y, x, y]
            } else {
                projected_bounds(crs, [west, s, east, n], sx.min(sy))?
            };
            let (x0, x1) = (col(left, west), col(right, east));
            let (y0, y1) = (row(top, n), row(bottom, s));
            if !global
                && !clamp_to_grid
                && (x1 < -1e-9
                    || y1 < -1e-9
                    || x0 > m.matrix_width as f64 + 1e-9
                    || y0 > m.matrix_height as f64 + 1e-9)
            {
                return None;
            }
            let (c0, c1) = indices(x0, x1, m.matrix_width);
            let (r0, r1) = indices(y0, y1, m.matrix_height);
            Some((c0, c1, r0, r1))
        })
    }

    /// Look up one of the built-in OGC TileMatrixSets by its canonical identifier
    /// (e.g. `"WebMercatorQuad"`, `"WorldCRS84Quad"`), returning
    /// [`TmsError::UnknownTileMatrixSet`] if `id` is not registered.
    #[inline]
    pub fn by_id(id: &str) -> Result<&'static Self, TmsError> {
        lookup_tms_or_err(id)
    }

    /// Construct a [`TmsDef`] and pre-index its integer zoom levels (`0..=32`) for O(1) lookup.
    pub const fn new(
        id: &'static str,
        title: &'static str,
        crs_uri: &'static str,
        epsg: u16,
        ordered_axes: [&'static str; 2],
        invert_axis: bool,
        matrices: &'static [TileMatrixDef],
    ) -> Self {
        Self {
            id,
            title,
            crs_uri,
            epsg,
            ordered_axes,
            invert_axis,
            matrices,
            zoom_index: build_zoom_index(matrices),
        }
    }

    /// Resolve this TileMatrixSet's [`CrsModel`] from [`Self::epsg`].
    pub fn crs_model(&self) -> Result<CrsModel, TmsError> {
        CrsModel::from_epsg(self.epsg).map_err(|source| TmsError::UnsupportedCrs {
            epsg: self.epsg,
            source,
        })
    }

    /// Look up a tile matrix by integer zoom level in O(1) time without allocation for `z <= 32`,
    /// falling back to a zero-allocation scan for higher zoom levels.
    #[inline]
    pub fn matrix(&self, z: u8) -> Option<&'static TileMatrixDef> {
        if let Some(&slot) = self.zoom_index.get(z as usize) {
            return slot.and_then(|idx| self.matrices.get(idx));
        }
        self.matrices.iter().find(|m| parse_ascii_u8(m.id) == Some(z))
    }

    /// Look up a tile matrix by its OGC string identifier (including negative IDs such as `"-10"`).
    #[inline]
    pub fn matrix_by_id(&self, id: &str) -> Option<&'static TileMatrixDef> {
        if let Some(z) = parse_ascii_u8(id) {
            return self.matrix(z);
        }
        self.matrices.iter().find(|m| m.id == id)
    }

    /// Return `[minx, miny, maxx, maxy]` in the TMS's native CRS, expanded by `buffer` pixels on
    /// all 4 sides.
    ///
    /// Coordinates are always returned in `(x/lon, y/lat)` order regardless of
    /// [`Self::ordered_axes`] or [`Self::invert_axis`].
    pub fn tile_bounds(&self, z: u8, x: u32, y: u32, buffer: f32, tile_size: u32) -> Option<[f64; 4]> {
        let m = self.matrix(z)?;
        self.tile_bounds_for_matrix(m, x, y, buffer, tile_size)
    }

    /// Return `[minx, miny, maxx, maxy]` for tile `(x, y)` in matrix `m`, expanded by `buffer`
    /// pixels on all 4 sides.
    ///
    /// Coordinates are always returned in `(x/lon, y/lat)` order regardless of
    /// [`Self::ordered_axes`] or [`Self::invert_axis`].
    pub fn tile_bounds_for_matrix(
        &self,
        m: &TileMatrixDef,
        x: u32,
        y: u32,
        buffer: f32,
        tile_size: u32,
    ) -> Option<[f64; 4]> {
        if tile_size == 0 || !buffer.is_finite() {
            return None;
        }
        let (tile_min_x, tile_max_y, span_x, span_y) = tile_origin_span(m, x, y)?;
        let pad_x = span_x * (buffer as f64 / tile_size as f64);
        let pad_y = span_y * (buffer as f64 / tile_size as f64);
        let min_x = tile_min_x - pad_x;
        let max_x = min_x + span_x + 2.0 * pad_x;
        let max_y = tile_max_y + pad_y;
        let min_y = max_y - span_y - 2.0 * pad_y;
        Some([min_x, min_y, max_x, max_y])
    }

    /// Map WGS84 `(lon, lat)` in degrees to the tile `(x, y)` containing it at zoom `z`.
    ///
    /// Returns `None` if `lon` or `lat` is non-finite or outside WGS84 / TMS domain bounds
    /// (for example `|lat| > 85.0511287798°` in `WebMercatorQuad`, or points outside a regional
    /// grid), or if zoom `z` is not defined in this TileMatrixSet.
    pub fn tile_at(&self, lon: f64, lat: f64, z: u8) -> Option<(u32, u32)> {
        if !lon.is_finite()
            || !lat.is_finite()
            || !(-180.0..=180.0).contains(&lon)
            || !(-90.0..=90.0).contains(&lat)
        {
            return None;
        }
        let m = self.matrix(z)?;
        if m.matrix_width == 0 || m.matrix_height == 0 {
            return None;
        }
        let crs = self.crs_model().ok()?;
        let (col, _, row, _) = self.coverage(m, &crs, [lon, lat, lon, lat], false)[0]?;
        let row = u32::try_from(row).ok()?;
        let (_, stride) = m.band_at(row.into());
        let stride = u64::from(stride);
        Some((u32::try_from(col - col % stride).ok()?, row))
    }

    /// Map WGS84 `(lon, lat)` in degrees to the [`TileCoord`] containing it at zoom `z`.
    ///
    /// Returns `None` under the same domain conditions as [`Self::tile_at`].
    #[inline]
    pub fn tile_at_lonlat(&self, lon: f64, lat: f64, z: u8) -> Option<TileCoord> {
        let (x, y) = self.tile_at(lon, lat, z)?;
        Some(TileCoord { z, x, y })
    }

    /// Construct the native-resolution [`GeoBox`] for `tile` in this TileMatrixSet.
    ///
    /// Shorthand for `GeoBox::from_tms_tile(self, tile.z, tile.x, tile.y, None)`.
    #[inline]
    pub fn geobox(&self, tile: TileCoord) -> Result<GeoBox, TmsError> {
        GeoBox::from_tms_tile(self, tile.z, tile.x, tile.y, None)
    }

    /// Return an iterator over all `(x, y)` tiles at zoom `z` covering `wgs84_bounds`
    /// (`[min_lon, min_lat, max_lon, max_lat]`).
    ///
    /// Returns `None` if zoom `z` is not defined, the TMS CRS cannot be constructed, or
    /// `wgs84_bounds` contains non-finite values or invalid latitudes (`min_lat > max_lat` or
    /// outside `[-90, 90]`). Returns an empty iterator when the bounding box does not intersect
    /// the tile matrix extent.
    ///
    /// Antimeridian-crossing bounding boxes (RFC 7946 `min_lon > max_lon` such as
    /// `[170.0, -10.0, -170.0, 10.0]`, or unwrapped intervals such as `[170.0, -10.0, 190.0, 10.0]`)
    /// are split cleanly into eastern and western column spans on global cylindrical/geographic
    /// grids without yielding tiles in the middle of the globe or duplicates.
    pub fn tiles_covering_wgs84(
        &self,
        wgs84_bounds: [f64; 4],
        z: u8,
    ) -> Option<TileRangeIter> {
        if !wgs84_bounds.iter().all(|v| v.is_finite()) {
            return None;
        }
        let [_, s, _, n] = wgs84_bounds;
        if s > n || s < -90.0 || n > 90.0 {
            return None;
        }
        let m = self.matrix(z)?;
        if m.matrix_width == 0 || m.matrix_height == 0 {
            return Some(TileRangeIter::empty());
        }
        if !m.cell_size.is_finite() || m.cell_size <= 0.0 || m.tile_width == 0 || m.tile_height == 0
        {
            return None;
        }
        let crs = self.crs_model().ok()?;
        let pieces = self.coverage(m, &crs, wgs84_bounds, false);
        let mut pieces = pieces.into_iter().flatten();
        let Some((mut c0, mut c1, mut r0, mut r1)) = pieces.next() else {
            return Some(TileRangeIter::empty());
        };
        let mut second = None;
        if let Some((left, right, top, bottom)) = pieces.next() {
            r0 = r0.min(top);
            r1 = r1.max(bottom);
            if left > c1
                && matches!(
                    crs,
                    CrsModel::Geographic | CrsModel::Epsg3857 | CrsModel::WorldMercator
                )
            {
                second = Some((left.try_into().ok()?, right.try_into().ok()?));
            } else {
                c0 = c0.min(left);
                c1 = c1.max(right);
            }
        }
        Some(TileRangeIter::from_spans(
            m,
            (c0.try_into().ok()?, c1.try_into().ok()?),
            second,
            r0.try_into().ok()?,
            r1.try_into().ok()?,
        ))
    }

    /// Compute `(min_col, max_col, min_row, max_row)` tile index limits for `wgs84_bounds`
    /// `[min_lon, min_lat, max_lon, max_lat]` at a given tile matrix, clamped to the matrix grid.
    pub fn tile_limits_for_wgs84_bounds(
        &self,
        m: &TileMatrixDef,
        wgs84_bounds: [f64; 4],
    ) -> (u64, u64, u64, u64) {
        let max_c = m.matrix_width.saturating_sub(1);
        let max_r = m.matrix_height.saturating_sub(1);
        let Ok(dst_crs) = self.crs_model() else {
            return (0, max_c, 0, max_r);
        };
        self.coverage(m, &dst_crs, wgs84_bounds, true)
            .into_iter()
            .flatten()
            .flat_map(|(c0, c1, r0, r1)| {
                m.row_bands(r0, r1).map(move |(start, end, stride)| {
                    let stride = u64::from(stride);
                    (c0 - c0 % stride, c1 - c1 % stride, start, end)
                })
            })
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)))
            .unwrap_or((0, max_c, 0, max_r))
    }

    /// Compute `(minzoom, maxzoom)` for a COG in this TileMatrixSet.
    pub fn zoom_range_for_cog(
        &self,
        src_crs: &CrsModel,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        ov_factor: f64,
    ) -> (u8, u8) {
        if self.id == "WebMercatorQuad" {
            return src_crs.web_mercator_zoom_range(pixel_to_crs, width, height, ov_factor);
        }
        if self.id == "WorldCRS84Quad" || self.id == "WGS1984Quad" {
            return src_crs.world_crs84_zoom_range(pixel_to_crs, width, height, ov_factor);
        }
        let Ok(dst_crs) = self.crs_model() else {
            return (0, 22);
        };
        let (x0, y0) = pixel_to_crs.forward(0.0, 0.0);
        let (x1, y1) = pixel_to_crs.forward(width as f64, height as f64);
        let (lo0, la0) = src_crs.to_lonlat_deg(x0, y0);
        let (lo1, la1) = src_crs.to_lonlat_deg(x1, y1);
        let (dx0, dy0) = dst_crs.from_lonlat_deg(lo0, la0);
        let (dx1, dy1) = dst_crs.from_lonlat_deg(lo1, la1);
        let diag_src = ((width as f64).hypot(height as f64)).max(1.0);
        let diag_dst = (dx1 - dx0).hypot(dy1 - dy0);
        let (first_z, last_z) = self
            .matrices
            .iter()
            .filter_map(|m| m.id.parse::<u8>().ok())
            .fold((u8::MAX, 0u8), |(lo, hi), z| (lo.min(z), hi.max(z)));
        let (first_z, last_z) = if first_z <= last_z {
            (first_z, last_z)
        } else {
            (0, 0)
        };
        let res = if diag_dst.is_finite() && diag_dst > 0.0 {
            diag_dst / diag_src
        } else {
            return (first_z, last_z.min(12).max(first_z));
        };
        let nearest = |target: f64| {
            let mut previous = None;
            for m in self.matrices {
                let Ok(z) = m.id.parse::<u8>() else { continue };
                if m.cell_size <= target {
                    if let Some((coarser, size)) = previous
                        && size / target < target / m.cell_size
                    {
                        return coarser;
                    }
                    return z;
                }
                previous = Some((z, m.cell_size));
            }
            last_z
        };
        (nearest(res * ov_factor.max(1.0)), nearest(res))
    }

    /// Serialize this TileMatrixSet definition to an OGC TileMatrixSet 2.0 JSON object.
    pub fn to_ogc_json(&self) -> serde_json::Value {
        let matrices: Vec<serde_json::Value> = self
            .matrices
            .iter()
            .map(|m| {
                let origin = if self.invert_axis {
                    [m.origin_y, m.origin_x]
                } else {
                    [m.origin_x, m.origin_y]
                };
                let mut matrix = serde_json::json!({
                    "id": m.id,
                    "scaleDenominator": m.scale_denominator,
                    "cellSize": m.cell_size,
                    "cornerOfOrigin": "topLeft",
                    "pointOfOrigin": origin,
                    "tileWidth": m.tile_width,
                    "tileHeight": m.tile_height,
                    "matrixWidth": m.matrix_width,
                    "matrixHeight": m.matrix_height,
                });
                if !m.variable_matrix_widths.is_empty() {
                    matrix["variableMatrixWidths"] = m.variable_matrix_widths.iter().map(|b| {
                        serde_json::json!({ "coalesce": b.coalesce, "minTileRow": b.min_tile_row, "maxTileRow": b.max_tile_row })
                    }).collect();
                }
                matrix
            })
            .collect();
        let wkss = match self.id {
            "WebMercatorQuad" => "http://www.opengis.net/def/wkss/OGC/1.0/GoogleMapsCompatible",
            "WorldCRS84Quad" => "http://www.opengis.net/def/wkss/OGC/1.0/GoogleCRS84Quad",
            "WorldMercatorWGS84Quad" => "http://www.opengis.net/def/wkss/OGC/1.0/WorldMercatorWGS84",
            _ => "http://www.opengis.net/def/wkss/OGC/1.0/GoogleMapsCompatible",
        };
        serde_json::json!({
            "id": self.id,
            "title": self.title,
            "uri": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", self.id),
            "wellKnownScaleSet": wkss,
            "crs": self.crs_uri,
            "orderedAxes": self.ordered_axes,
            "tileMatrices": matrices,
        })
    }
}

/// Look up a built-in TileMatrixSet by `id` and serialize it as OGC TileMatrixSet 2.0 JSON.
pub fn get_tms_def_json(id: &str) -> Result<serde_json::Value, TmsError> {
    lookup_tms(id)
        .map(TmsDef::to_ogc_json)
        .ok_or_else(|| TmsError::UnknownTileMatrixSet(id.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_13_tms_are_registered_and_have_valid_crs() {
        assert_eq!(ALL_TMS.len(), 13);
        for tms in ALL_TMS {
            assert!(lookup_tms(tms.id).is_some(), "missing {}", tms.id);
            assert!(
                tms.crs_model().is_ok(),
                "failed to build CrsModel for {} (EPSG:{})",
                tms.id,
                tms.epsg
            );
            let json = get_tms_def_json(tms.id).unwrap();
            assert_eq!(json["id"], tms.id);
        }
        assert!(matches!(
            get_tms_def_json("NoSuchTms"),
            Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "NoSuchTms"
        ));
    }

    #[test]
    fn tile_limits_handle_antimeridian_bounds() {
        let tms = lookup_tms("WorldCRS84Quad").unwrap();
        let m1 = tms.matrix(1).unwrap();
        // RFC 7946 w > e crossing antimeridian
        let (c0, c1, _, _) = tms.tile_limits_for_wgs84_bounds(m1, [170.0, -10.0, -170.0, 10.0]);
        assert_eq!((c0, c1), (0, m1.matrix_width - 1));
        // Unwrapped e > 180 crossing antimeridian
        let (c0b, c1b, _, _) = tms.tile_limits_for_wgs84_bounds(m1, [170.0, -20.0, 190.0, 0.0]);
        assert_eq!((c0b, c1b), (0, m1.matrix_width - 1));
    }

    #[test]
    fn tile_bounds_rejects_zero_tile_size_and_non_finite_buffer() {
        let tms = lookup_tms_or_err("WebMercatorQuad").unwrap();
        assert_eq!(tms.tile_bounds(4, 3, 5, 64.0, 0), None);
        assert_eq!(tms.tile_bounds(4, 3, 5, 0.0, 0), None);
        assert_eq!(tms.tile_bounds(4, 3, 5, f32::NAN, 256), None);
        assert_eq!(tms.tile_bounds(4, 3, 5, f32::INFINITY, 256), None);
        assert!(tms.tile_bounds(4, 3, 5, 64.0, 256).is_some());
    }

    #[test]
    fn lookup_tms_or_err_returns_typed_error_for_unknown_id() {
        let wm = lookup_tms_or_err("WebMercatorQuad").unwrap();
        assert_eq!(wm.epsg, 3857);
        assert!(matches!(
            lookup_tms_or_err("DoesNotExist"),
            Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "DoesNotExist"
        ));
    }

    #[test]
    fn matrix_lookup_matches_string_scan_across_all_tms_and_out_of_range_zooms() {
        for tms in ALL_TMS {
            for z in 0u8..=30 {
                let expected = tms.matrices.iter().find(|m| m.id == z.to_string());
                let got = tms.matrix(z);
                assert_eq!(
                    got.map(|m| m.id),
                    expected.map(|m| m.id),
                    "TMS {} zoom {z} mismatch",
                    tms.id
                );
                assert_eq!(
                    tms.matrix_by_id(&z.to_string()).map(|m| m.id),
                    expected.map(|m| m.id),
                    "TMS {} matrix_by_id({z}) mismatch",
                    tms.id
                );
            }
            for z in [31u8, 32, 33, 64, 255] {
                assert!(
                    tms.matrix(z).is_none(),
                    "TMS {} expected None for out-of-range zoom {z}",
                    tms.id
                );
            }
        }
        // Negative IDs in CDB1GlobalGrid still resolve via matrix_by_id.
        let cdb = lookup_tms("CDB1GlobalGrid").unwrap();
        assert_eq!(cdb.matrix_by_id("-10").map(|m| m.id), Some("-10"));
        assert_eq!(cdb.matrix_by_id("01").map(|m| m.id), None);
        // UTM31WGS84Quad starts at zoom 1 (no zoom 0).
        let utm31 = lookup_tms("UTM31WGS84Quad").unwrap();
        assert!(utm31.matrix(0).is_none());
        assert_eq!(utm31.matrix(1).map(|m| m.id), Some("1"));

        // Custom TMS with zoom > 32 and non-numeric ID exercises fallback paths.
        const CUSTOM_MATRICES: &[TileMatrixDef] = &[
            TileMatrixDef {
                id: "custom-a",
                scale_denominator: 1.0,
                cell_size: 1.0,
                origin_x: 0.0,
                origin_y: 100.0,
                tile_width: 256,
                tile_height: 256,
                matrix_width: 1,
                matrix_height: 1,
                variable_matrix_widths: &[],
            },
            TileMatrixDef {
                id: "35",
                scale_denominator: 0.5,
                cell_size: 0.5,
                origin_x: 0.0,
                origin_y: 100.0,
                tile_width: 256,
                tile_height: 256,
                matrix_width: 2,
                matrix_height: 2,
                variable_matrix_widths: &[],
            },
        ];
        const CUSTOM_TMS: TmsDef = TmsDef::new(
            "Custom",
            "Custom",
            "http://www.opengis.net/def/crs/EPSG/0/3857",
            3857,
            ["X", "Y"],
            false,
            CUSTOM_MATRICES,
        );
        assert_eq!(CUSTOM_TMS.matrix(35).map(|m| m.id), Some("35"));
        assert!(CUSTOM_TMS.matrix(34).is_none());
        assert_eq!(CUSTOM_TMS.matrix_by_id("custom-a").map(|m| m.id), Some("custom-a"));
    }

    #[test]
    fn tile_origin_span_computes_unbuffered_bounds_and_rejects_oob() {
        let wm = lookup_tms("WebMercatorQuad").unwrap();
        let m4 = wm.matrix(4).unwrap();
        let (ox, oy, sx, sy) = tile_origin_span(m4, 3, 5).unwrap();
        let [min_x, min_y, max_x, max_y] = wm.tile_bounds_for_matrix(m4, 3, 5, 0.0, 256).unwrap();
        assert!((ox - min_x).abs() < 1e-9);
        assert!((oy - max_y).abs() < 1e-9);
        assert!(((ox + sx) - max_x).abs() < 1e-9);
        assert!(((oy - sy) - min_y).abs() < 1e-9);

        // Out-of-bounds coordinates rejected
        assert_eq!(tile_origin_span(m4, 16, 0), None);
        assert_eq!(tile_origin_span(m4, 0, 16), None);
    }

    #[test]
    fn tms_by_id_resolves_known_and_rejects_unknown() {
        let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
        assert_eq!(wm.id, "WebMercatorQuad");
        assert_eq!(wm.epsg, 3857);
        let crs84 = TmsDef::by_id("WorldCRS84Quad").unwrap();
        assert_eq!(crs84.epsg, 4326);
        assert!(matches!(
            TmsDef::by_id("UnknownGrid"),
            Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "UnknownGrid"
        ));
    }

    #[test]
    fn tile_at_maps_wgs84_and_rejects_out_of_domain_and_non_finite() {
        let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
        // z=0 single tile
        assert_eq!(wm.tile_at(0.0, 0.0, 0), Some((0, 0)));
        assert_eq!(wm.tile_at(-180.0, 85.0, 0), Some((0, 0)));
        assert_eq!(wm.tile_at(180.0, -85.0, 0), Some((0, 0)));
        // z=1 quadrants
        assert_eq!(wm.tile_at(-90.0, 45.0, 1), Some((0, 0)));
        assert_eq!(wm.tile_at(90.0, 45.0, 1), Some((1, 0)));
        assert_eq!(wm.tile_at(-90.0, -45.0, 1), Some((0, 1)));
        assert_eq!(wm.tile_at(90.0, -45.0, 1), Some((1, 1)));
        // San Francisco at z=4
        assert_eq!(wm.tile_at(-122.4194, 37.7749, 4), Some((2, 6)));
        // Beyond Web Mercator latitude limit
        assert_eq!(wm.tile_at(0.0, 89.0, 2), None);
        assert_eq!(wm.tile_at(0.0, -89.0, 2), None);
        // Invalid WGS84 coords, non-finite, unknown zoom
        assert_eq!(wm.tile_at(181.0, 0.0, 2), None);
        assert_eq!(wm.tile_at(0.0, 91.0, 2), None);
        assert_eq!(wm.tile_at(f64::NAN, 0.0, 2), None);
        assert_eq!(wm.tile_at(0.0, f64::INFINITY, 2), None);
        assert_eq!(wm.tile_at(0.0, 0.0, 30), None);

        // WorldCRS84Quad (2x1 at z=0)
        let crs84 = TmsDef::by_id("WorldCRS84Quad").unwrap();
        assert_eq!(crs84.tile_at(-90.0, 0.0, 0), Some((0, 0)));
        assert_eq!(crs84.tile_at(90.0, 0.0, 0), Some((1, 0)));
        assert_eq!(crs84.tile_at(180.0, -90.0, 0), Some((1, 0)));

        // Regional TMS: UTM31WGS84Quad has no z=0 and rejects points far outside zone 31
        let utm31 = TmsDef::by_id("UTM31WGS84Quad").unwrap();
        assert_eq!(utm31.tile_at(3.0, 45.0, 0), None);
        assert!(utm31.tile_at(3.0, 45.0, 1).is_some());
        assert_eq!(utm31.tile_at(-120.0, 0.0, 1), None);
    }

    #[test]
    fn tiles_covering_wgs84_handles_normal_antimeridian_and_edge_cases() {
        let wm = TmsDef::by_id("WebMercatorQuad").unwrap();

        // Normal bbox around null island at z=2 (4x4): touches (1,1), (2,1), (1,2), (2,2)
        let iter = wm.tiles_covering_wgs84([-10.0, -10.0, 10.0, 10.0], 2).unwrap();
        assert_eq!(iter.size_hint(), (4, Some(4)));
        let tiles: Vec<(u32, u32)> = iter.collect();
        assert_eq!(tiles, vec![(1, 1), (2, 1), (1, 2), (2, 2)]);

        // Antimeridian crossing (RFC 7946 w > e) at z=4 (16x16):
        // Should ONLY yield columns 0 and 15 across rows 7..=8 (4 tiles, not 32!)
        let am_iter = wm.tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 4).unwrap();
        assert_eq!(am_iter.size_hint(), (4, Some(4)));
        let am_tiles: Vec<(u32, u32)> = am_iter.collect();
        assert_eq!(am_tiles, vec![(0, 7), (15, 7), (0, 8), (15, 8)]);

        // Unwrapped antimeridian crossing [170, -10, 190, 10] produces identical tiles
        let am_unwrapped: Vec<(u32, u32)> = wm
            .tiles_covering_wgs84([170.0, -10.0, 190.0, 10.0], 4)
            .unwrap()
            .collect();
        assert_eq!(am_unwrapped, am_tiles);

        // Antimeridian crossing at z=0 and z=1 merges touching/overlapping spans without duplicates
        let z0_tiles: Vec<(u32, u32)> = wm
            .tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 0)
            .unwrap()
            .collect();
        assert_eq!(z0_tiles, vec![(0, 0)]);

        let z1_tiles: Vec<(u32, u32)> = wm
            .tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 1)
            .unwrap()
            .collect();
        assert_eq!(z1_tiles, vec![(0, 0), (1, 0), (0, 1), (1, 1)]);

        // Entirely above Web Mercator max latitude yields empty iterator
        let polar_empty: Vec<(u32, u32)> = wm
            .tiles_covering_wgs84([-10.0, 86.0, 10.0, 89.0], 2)
            .unwrap()
            .collect();
        assert!(polar_empty.is_empty());

        // Unknown zoom, inverted latitude, or NaN returns None
        assert!(wm.tiles_covering_wgs84([-10.0, -10.0, 10.0, 10.0], 30).is_none());
        assert!(wm.tiles_covering_wgs84([-10.0, 20.0, 10.0, 10.0], 2).is_none());
        assert!(wm.tiles_covering_wgs84([f64::NAN, -10.0, 10.0, 10.0], 2).is_none());
    }

    #[test]
    fn lookup_tms_exact_case_and_unknown_errors() {
        for tms in ALL_TMS {
            assert_eq!(lookup_tms(tms.id).unwrap().id, tms.id);
            assert_eq!(lookup_tms_or_err(tms.id).unwrap().id, tms.id);
            assert_eq!(TmsDef::by_id(tms.id).unwrap().id, tms.id);
        }

        // Canonical OGC TMS identifiers are case-sensitive exact matches
        for bad in [
            "webmercatorquad",
            "WEBMERCATORQUAD",
            "worldcrs84quad",
            " WebMercatorQuad ",
            "",
            "UnknownTMS",
        ] {
            assert!(lookup_tms(bad).is_none(), "expected None for {bad:?}");
            assert!(
                matches!(
                    lookup_tms_or_err(bad),
                    Err(TmsError::UnknownTileMatrixSet(ref id)) if id == bad
                ),
                "expected UnknownTileMatrixSet for {bad:?}"
            );
            assert!(matches!(
                TmsDef::by_id(bad),
                Err(TmsError::UnknownTileMatrixSet(ref id)) if id == bad
            ));
        }
    }

    #[test]
    fn all_tms_matrix_bounds_out_of_range_coords_and_ogc_json() {
        for tms in ALL_TMS {
            let json = tms.to_ogc_json();
            assert_eq!(json["id"], tms.id);
            assert_eq!(json["title"], tms.title);
            assert_eq!(json["crs"], tms.crs_uri);
            assert_eq!(json["orderedAxes"][0], tms.ordered_axes[0]);
            assert_eq!(json["orderedAxes"][1], tms.ordered_axes[1]);
            let matrices = json["tileMatrices"].as_array().unwrap();
            assert_eq!(matrices.len(), tms.matrices.len());

            // Verify pointOfOrigin honors invert_axis and cornerOfOrigin is topLeft
            let first = &tms.matrices[0];
            assert_eq!(matrices[0]["cornerOfOrigin"], "topLeft");
            let expected_origin = if tms.invert_axis {
                serde_json::json!([first.origin_y, first.origin_x])
            } else {
                serde_json::json!([first.origin_x, first.origin_y])
            };
            assert_eq!(matrices[0]["pointOfOrigin"], expected_origin);

            // Check first integer zoom level matrix bounds & out-of-range InvalidTileCoord
            let first_z = tms
                .matrices
                .iter()
                .find_map(|m| m.id.parse::<u8>().ok())
                .expect("every TMS has at least one integer zoom");
            let m = tms.matrix(first_z).unwrap();
            let max_x = (m.matrix_width - 1) as u32;
            let max_y = (m.matrix_height - 1) as u32;
            assert!(tms.tile_bounds(first_z, 0, 0, 0.0, 256).is_some());
            assert!(tms.tile_bounds(first_z, max_x, max_y, 0.0, 256).is_some());
            assert!(tms.geobox(TileCoord { z: first_z, x: 0, y: 0 }).is_ok());

            // Out-of-range column, row, and zoom produce None / InvalidTileCoord
            assert_eq!(tms.tile_bounds(first_z, max_x + 1, 0, 0.0, 256), None);
            assert_eq!(tms.tile_bounds(first_z, 0, max_y + 1, 0.0, 256), None);
            assert_eq!(tms.tile_bounds(255, 0, 0, 0.0, 256), None);
            assert!(matches!(
                tms.geobox(TileCoord { z: first_z, x: max_x + 1, y: 0 }),
                Err(TmsError::InvalidTileCoord { z, x, y, .. }) if z == first_z && x == max_x + 1 && y == 0
            ));
            assert!(matches!(
                tms.geobox(TileCoord { z: 255, x: 0, y: 0 }),
                Err(TmsError::InvalidTileCoord { z: 255, .. })
            ));
        }

        // Verify wellKnownScaleSet mapping on key OGC grids
        assert!(
            lookup_tms("WebMercatorQuad").unwrap().to_ogc_json()["wellKnownScaleSet"]
                .as_str()
                .unwrap()
                .ends_with("GoogleMapsCompatible")
        );
        assert!(
            lookup_tms("WorldCRS84Quad").unwrap().to_ogc_json()["wellKnownScaleSet"]
                .as_str()
                .unwrap()
                .ends_with("GoogleCRS84Quad")
        );
        assert!(
            lookup_tms("WorldMercatorWGS84Quad").unwrap().to_ogc_json()["wellKnownScaleSet"]
                .as_str()
                .unwrap()
                .ends_with("WorldMercatorWGS84")
        );
    }

    #[test]
    fn tile_bounds_buffer_tile_at_lonlat_and_zoom_range_for_cog() {
        let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
        let unbuf = wm.tile_bounds(2, 1, 1, 0.0, 256).unwrap();
        let buf = wm.tile_bounds(2, 1, 1, 64.0, 256).unwrap();
        let span_x = unbuf[2] - unbuf[0];
        let span_y = unbuf[3] - unbuf[1];
        // 64 / 256 = 0.25 tile span expansion on all 4 sides
        assert!((unbuf[0] - buf[0] - 0.25 * span_x).abs() < 1e-6);
        assert!((buf[2] - unbuf[2] - 0.25 * span_x).abs() < 1e-6);
        assert!((unbuf[1] - buf[1] - 0.25 * span_y).abs() < 1e-6);
        assert!((buf[3] - unbuf[3] - 0.25 * span_y).abs() < 1e-6);

        assert_eq!(
            wm.tile_at_lonlat(-122.4194, 37.7749, 4),
            Some(TileCoord { z: 4, x: 2, y: 6 })
        );
        assert_eq!(wm.tile_at_lonlat(0.0, 89.0, 4), None);

        // zoom_range_for_cog across WebMercatorQuad, WorldCRS84Quad, and EuropeanETRS89_LAEAQuad
        let affine = Affine2D {
            a: 100.0,
            b: 0.0,
            c: 4_000_000.0,
            d: 0.0,
            e: -100.0,
            f: 3_000_000.0,
        };
        let laea_crs = CrsModel::from_epsg(3035).unwrap();
        // 1024x1024 @ 100 m/px in EPSG:3035 (~102.4 km square):
        // Verify a non-degenerate zoom range (`0 < min_z < max_z`) plus monotonicity across grids.
        let wm_range = wm.zoom_range_for_cog(&laea_crs, &affine, 1024, 1024, 4.0);
        assert!(wm_range.0 > 0 && wm_range.0 < wm_range.1, "wm_range={wm_range:?}");
        for tms_id in ["WebMercatorQuad", "WorldCRS84Quad", "EuropeanETRS89_LAEAQuad"] {
            let tms = TmsDef::by_id(tms_id).unwrap();
            let (min_z, max_z) = tms.zoom_range_for_cog(&laea_crs, &affine, 1024, 1024, 4.0);
            assert!(min_z <= max_z, "{tms_id}: min_z={min_z} > max_z={max_z}");
        }
        // Halving pixel size (doubling resolution) must raise max_z by 1 on WebMercatorQuad.
        let affine_2x = Affine2D { a: 50.0, e: -50.0, ..affine };
        let wm_range_2x = wm.zoom_range_for_cog(&laea_crs, &affine_2x, 2048, 2048, 4.0);
        assert_eq!(wm_range_2x.1, wm_range.1 + 1);
    }

    #[test]
    fn high_zoom_projected_bbox_does_not_blow_up_to_full_grid() {
        let tms = TmsDef::by_id("NZTM2000Quad").unwrap();
        let crs = tms.crs_model().unwrap();
        let m = tms.matrices.last().unwrap();
        let [Some((min_x, max_x, min_y, max_y)), None] =
            tms.coverage(m, &crs, [170.0, -45.0, 178.0, -35.0], false)
        else {
            panic!("expected single finite tile coverage range");
        };
        assert!(min_x > 0 || max_x + 1 < m.matrix_width);
        assert!(min_y > 0 || max_y + 1 < m.matrix_height);
    }
}

