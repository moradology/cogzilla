//! The 13 OGC TileMatrixSet 2.0 definitions used by TiTiler 2.4, based on `morecantile`.
//!
//! For `CDB1GlobalGrid` and `GNOSISGlobalGrid`, we use exact dyadic cell sizes
//! (`2^(-10-z)` and `0.3515625 / 2^z` degrees respectively). The rounded OGC
//! `cellSize` values used by `morecantile` can shift tile footprints at high zoom.
//! `WGS1984Quad`, `WorldCRS84Quad` and `WorldMercatorWGS84Quad` also use cell sizes
//! derived from their full extents so matrix metadata agrees with tile bounds.
//! Use [`TmsDef::matrix`] to keep the owning set with the matrix during geometry operations.

use cogzilla_proj::edge_bounds::EdgeBoundsAcc;
use cogzilla_proj::{CrsModel, CrsZoomExt, Projection, max_overview_level, suggested_warp_grid};
use cogzilla_raster::{Affine2D, TileCoord, Wgs84Extent};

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
    /// Width and height of one nominal tile in native CRS units, before column coalescence.
    #[inline]
    pub fn tile_span(&self) -> [f64; 2] {
        [
            self.cell_size * f64::from(self.tile_width),
            self.cell_size * f64::from(self.tile_height),
        ]
    }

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
    pub epsg: u32,
    /// OGC axis labels in CRS definition order (used for OGC JSON serialization).
    pub ordered_axes: [&'static str; 2],
    /// Whether OGC JSON `pointOfOrigin` swaps `(origin_x, origin_y)` to `[origin_y, origin_x]`.
    pub invert_axis: bool,
    /// Optional OGC Well-Known Scale Set URI emitted in OGC JSON (`wellKnownScaleSet`).
    pub well_known_scale_set: Option<&'static str>,
    /// Registered OGC TileMatrixSet URI emitted in OGC JSON (`uri`), if any.
    pub uri: Option<&'static str>,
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
    TileMatrixDef {
        id: "-10",
        scale_denominator: 397569609.9759771_f64,
        cell_size: 1.0_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1,
        tile_height: 1,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-9",
        scale_denominator: 198784804.98798856_f64,
        cell_size: 0.5_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 2,
        tile_height: 2,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-8",
        scale_denominator: 99392402.49399428_f64,
        cell_size: 0.25_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 4,
        tile_height: 4,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-7",
        scale_denominator: 49696201.24699714_f64,
        cell_size: 0.125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 8,
        tile_height: 8,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-6",
        scale_denominator: 24848100.62349857_f64,
        cell_size: 0.0625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 16,
        tile_height: 16,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-5",
        scale_denominator: 12424050.311749285_f64,
        cell_size: 0.03125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 32,
        tile_height: 32,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-4",
        scale_denominator: 6212025.155874643_f64,
        cell_size: 0.015625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 64,
        tile_height: 64,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-3",
        scale_denominator: 3106012.5779373213_f64,
        cell_size: 0.0078125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 128,
        tile_height: 128,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-2",
        scale_denominator: 1553006.2889686606_f64,
        cell_size: 0.00390625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "-1",
        scale_denominator: 776503.1444843303_f64,
        cell_size: 0.001953125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 512,
        tile_height: 512,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "0",
        scale_denominator: 388251.57224216516_f64,
        cell_size: 0.0009765625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 360,
        matrix_height: 180,
        variable_matrix_widths: &cdb_widths(1),
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 194125.78612108258_f64,
        cell_size: 0.00048828125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 720,
        matrix_height: 360,
        variable_matrix_widths: &cdb_widths(2),
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 97062.89306054129_f64,
        cell_size: 0.000244140625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 1440,
        matrix_height: 720,
        variable_matrix_widths: &cdb_widths(4),
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 48531.446530270645_f64,
        cell_size: 0.0001220703125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 2880,
        matrix_height: 1440,
        variable_matrix_widths: &cdb_widths(8),
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 24265.723265135322_f64,
        cell_size: 6.103515625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 5760,
        matrix_height: 2880,
        variable_matrix_widths: &cdb_widths(16),
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 12132.861632567661_f64,
        cell_size: 3.0517578125e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 11520,
        matrix_height: 5760,
        variable_matrix_widths: &cdb_widths(32),
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 6066.430816283831_f64,
        cell_size: 1.52587890625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 23040,
        matrix_height: 11520,
        variable_matrix_widths: &cdb_widths(64),
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 3033.2154081419153_f64,
        cell_size: 7.62939453125e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 46080,
        matrix_height: 23040,
        variable_matrix_widths: &cdb_widths(128),
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 1516.6077040709577_f64,
        cell_size: 3.814697265625e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 92160,
        matrix_height: 46080,
        variable_matrix_widths: &cdb_widths(256),
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 758.3038520354788_f64,
        cell_size: 1.9073486328125e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 184320,
        matrix_height: 92160,
        variable_matrix_widths: &cdb_widths(512),
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 379.1519260177394_f64,
        cell_size: 9.5367431640625e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 368640,
        matrix_height: 184320,
        variable_matrix_widths: &cdb_widths(1024),
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 189.5759630088697_f64,
        cell_size: 4.76837158203125e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 737280,
        matrix_height: 368640,
        variable_matrix_widths: &cdb_widths(2048),
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 94.7879815044349_f64,
        cell_size: 2.384185791015625e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 1474560,
        matrix_height: 737280,
        variable_matrix_widths: &cdb_widths(4096),
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 47.3939907522174_f64,
        cell_size: 1.1920928955078125e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 2949120,
        matrix_height: 1474560,
        variable_matrix_widths: &cdb_widths(8192),
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 23.6969953761087_f64,
        cell_size: 5.960464477539063e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 5898240,
        matrix_height: 2949120,
        variable_matrix_widths: &cdb_widths(16384),
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 11.8484976880544_f64,
        cell_size: 2.9802322387695312e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 11796480,
        matrix_height: 5898240,
        variable_matrix_widths: &cdb_widths(32768),
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 5.9242488440272_f64,
        cell_size: 1.4901161193847656e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 23592960,
        matrix_height: 11796480,
        variable_matrix_widths: &cdb_widths(65536),
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 2.9621244220136_f64,
        cell_size: 7.450580596923828e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 47185920,
        matrix_height: 23592960,
        variable_matrix_widths: &cdb_widths(131072),
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 1.4810622110068_f64,
        cell_size: 3.725290298461914e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 94371840,
        matrix_height: 47185920,
        variable_matrix_widths: &cdb_widths(262144),
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 0.7405311055034_f64,
        cell_size: 1.862645149230957e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 188743680,
        matrix_height: 94371840,
        variable_matrix_widths: &cdb_widths(524288),
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 0.3702655527517_f64,
        cell_size: 9.313225746154785e-10_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 377487360,
        matrix_height: 188743680,
        variable_matrix_widths: &cdb_widths(1048576),
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 0.1851327763758_f64,
        cell_size: 4.656612873077393e-10_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 1024,
        tile_height: 1024,
        matrix_width: 754974720,
        matrix_height: 377487360,
        variable_matrix_widths: &cdb_widths(2097152),
    },
];

macro_rules! fixed_width_matrices {
    ($(TileMatrixDef { $($fields:tt)* }),* $(,)?) => {
        &[$(TileMatrixDef { variable_matrix_widths: &[], $($fields)* }),*]
    };
}

const MATRICES_CANADIANNAD83_LCC: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 145000000.0_f64,
        cell_size: 38364.6600626534_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 5,
        matrix_height: 5
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 85000000.0_f64,
        cell_size: 22489.6283125899_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 50000000.0_f64,
        cell_size: 13229.1931250529_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 13,
        matrix_height: 14
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 30000000.0_f64,
        cell_size: 7937.51587503175_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 21,
        matrix_height: 22
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 17500000.0_f64,
        cell_size: 4630.21759376852_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 36,
        matrix_height: 38
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 10000000.0_f64,
        cell_size: 2645.83862501058_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 62,
        matrix_height: 66
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 6000000.0_f64,
        cell_size: 1587.50317500635_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 103,
        matrix_height: 110
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 3500000.0_f64,
        cell_size: 926.043518753704_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 177,
        matrix_height: 188
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 2000000.0_f64,
        cell_size: 529.167725002116_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 309,
        matrix_height: 329
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 1200000.0_f64,
        cell_size: 317.50063500127_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 515,
        matrix_height: 548
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 700000.0_f64,
        cell_size: 185.20870375074_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 882,
        matrix_height: 938
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 420000.0_f64,
        cell_size: 111.125222250444_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1470,
        matrix_height: 1563
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 250000.0_f64,
        cell_size: 66.1459656252646_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2469,
        matrix_height: 2626
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 145000.0_f64,
        cell_size: 38.3646600626534_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4257,
        matrix_height: 4528
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 85000.0_f64,
        cell_size: 22.4896283125899_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 7262,
        matrix_height: 7723
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 50000.0_f64,
        cell_size: 13.2291931250529_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 12344,
        matrix_height: 13130
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 30000.0_f64,
        cell_size: 7.93751587503175_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 20574,
        matrix_height: 21882
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 17500.0_f64,
        cell_size: 4.63021759376852_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 35269,
        matrix_height: 37512
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 10000.0_f64,
        cell_size: 2.64583862501058_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 61720,
        matrix_height: 65646
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 6000.0_f64,
        cell_size: 1.58750317500635_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 102866,
        matrix_height: 109409
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 3500.0_f64,
        cell_size: 0.926043518753704_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 176341,
        matrix_height: 187558
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 2000.0_f64,
        cell_size: 0.529167725002116_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 308596,
        matrix_height: 328227
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 1200.0_f64,
        cell_size: 0.31750063500127_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 514327,
        matrix_height: 547044
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 700.0_f64,
        cell_size: 0.18520870375074_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 881703,
        matrix_height: 937790
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 420.0_f64,
        cell_size: 0.111125222250444_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1469505,
        matrix_height: 1562983
    },
    TileMatrixDef {
        id: "25",
        scale_denominator: 250.0_f64,
        cell_size: 0.0661459656252645_f64,
        origin_x: -34655800.0_f64,
        origin_y: 39310000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2468768,
        matrix_height: 2625811
    },
];

const MATRICES_EUROPEANETRS89_LAEAQUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 62779017.8571428_f64,
        cell_size: 17578.125_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 31389508.9285714_f64,
        cell_size: 8789.0625_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 15694754.4642857_f64,
        cell_size: 4394.53125_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 7847377.23214285_f64,
        cell_size: 2197.265625_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 3923688.61607142_f64,
        cell_size: 1098.6328125_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 1961844.30803571_f64,
        cell_size: 549.31640625_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 980922.154017857_f64,
        cell_size: 274.658203125_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 490461.077008928_f64,
        cell_size: 137.3291015625_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 245230.538504464_f64,
        cell_size: 68.6645507812_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 122615.269252232_f64,
        cell_size: 34.3322753906_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 61307.634626116_f64,
        cell_size: 17.1661376953_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 30653.817313058_f64,
        cell_size: 8.5830688477_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 15326.908656529_f64,
        cell_size: 4.2915344238_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 7663.45432826451_f64,
        cell_size: 2.1457672119_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 3831.72716413225_f64,
        cell_size: 1.072883606_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 1915.86358206612_f64,
        cell_size: 0.536441803_f64,
        origin_x: 2000000.0_f64,
        origin_y: 5500000.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 32768
    },
];

/// GNOSIS Global Grid coalescence at level `z = N / 2`: row 0 spans `2^z` columns and rows
/// `2^(k-1)..2^k` span `2^(z-k)` for `k` in `1..z`, mirrored in the southern half.
const fn gnosis_widths<const N: usize>() -> [VariableMatrixWidth; N] {
    let z = (N / 2) as u32;
    let height = 2u32 << z;
    let mut out = [VariableMatrixWidth {
        coalesce: 1,
        min_tile_row: 0,
        max_tile_row: 0,
    }; N];
    let mut k = 0;
    while k < z {
        let (min, max) = if k == 0 {
            (0, 0)
        } else {
            (1 << (k - 1), (1 << k) - 1)
        };
        let coalesce = 1 << (z - k);
        out[k as usize] = VariableMatrixWidth {
            coalesce,
            min_tile_row: min,
            max_tile_row: max,
        };
        out[N - 1 - k as usize] = VariableMatrixWidth {
            coalesce,
            min_tile_row: height - 1 - max,
            max_tile_row: height - 1 - min,
        };
        k += 1;
    }
    out
}

const MATRICES_GNOSISGLOBALGRID: &[TileMatrixDef] = &[
    TileMatrixDef {
        id: "0",
        scale_denominator: 139770566.00717944_f64,
        cell_size: 0.3515625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 2,
        variable_matrix_widths: &[],
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 69885283.00358972_f64,
        cell_size: 0.17578125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 4,
        variable_matrix_widths: &gnosis_widths::<2>(),
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 34942641.50179486_f64,
        cell_size: 0.087890625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 8,
        variable_matrix_widths: &gnosis_widths::<4>(),
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 17471320.75089743_f64,
        cell_size: 0.0439453125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 16,
        variable_matrix_widths: &gnosis_widths::<6>(),
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 8735660.375448715_f64,
        cell_size: 0.02197265625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 32,
        variable_matrix_widths: &gnosis_widths::<8>(),
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 4367830.1877243575_f64,
        cell_size: 0.010986328125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 64,
        variable_matrix_widths: &gnosis_widths::<10>(),
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 2183915.0938621787_f64,
        cell_size: 0.0054931640625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 128,
        variable_matrix_widths: &gnosis_widths::<12>(),
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 1091957.5469310894_f64,
        cell_size: 0.00274658203125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 256,
        variable_matrix_widths: &gnosis_widths::<14>(),
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 545978.7734655447_f64,
        cell_size: 0.001373291015625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 512,
        variable_matrix_widths: &gnosis_widths::<16>(),
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 272989.38673277234_f64,
        cell_size: 0.0006866455078125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 1024,
        variable_matrix_widths: &gnosis_widths::<18>(),
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 136494.69336638617_f64,
        cell_size: 0.00034332275390625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 2048,
        variable_matrix_widths: &gnosis_widths::<20>(),
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 68247.34668319309_f64,
        cell_size: 0.000171661376953125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 4096,
        variable_matrix_widths: &gnosis_widths::<22>(),
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 34123.67334159654_f64,
        cell_size: 8.58306884765625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 8192,
        variable_matrix_widths: &gnosis_widths::<24>(),
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 17061.83667079827_f64,
        cell_size: 4.291534423828125e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 16384,
        variable_matrix_widths: &gnosis_widths::<26>(),
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 8530.918335399136_f64,
        cell_size: 2.1457672119140625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 32768,
        variable_matrix_widths: &gnosis_widths::<28>(),
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 4265.459167699568_f64,
        cell_size: 1.0728836059570312e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 65536,
        variable_matrix_widths: &gnosis_widths::<30>(),
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 2132.729583849784_f64,
        cell_size: 5.364418029785156e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 131072,
        variable_matrix_widths: &gnosis_widths::<32>(),
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 1066.364791924892_f64,
        cell_size: 2.682209014892578e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 262144,
        variable_matrix_widths: &gnosis_widths::<34>(),
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 533.182395962446_f64,
        cell_size: 1.341104507446289e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 524288,
        variable_matrix_widths: &gnosis_widths::<36>(),
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 266.591197981223_f64,
        cell_size: 6.705522537231445e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 1048576,
        variable_matrix_widths: &gnosis_widths::<38>(),
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 133.2955989906115_f64,
        cell_size: 3.3527612686157227e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 2097152,
        variable_matrix_widths: &gnosis_widths::<40>(),
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 66.6477994953057_f64,
        cell_size: 1.6763806343078613e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 4194304,
        variable_matrix_widths: &gnosis_widths::<42>(),
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 33.3238997476529_f64,
        cell_size: 8.381903171539307e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16777216,
        matrix_height: 8388608,
        variable_matrix_widths: &gnosis_widths::<44>(),
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 16.6619498738264_f64,
        cell_size: 4.190951585769653e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 33554432,
        matrix_height: 16777216,
        variable_matrix_widths: &gnosis_widths::<46>(),
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 8.3309749369132_f64,
        cell_size: 2.0954757928848267e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 67108864,
        matrix_height: 33554432,
        variable_matrix_widths: &gnosis_widths::<48>(),
    },
    TileMatrixDef {
        id: "25",
        scale_denominator: 4.1654874684566_f64,
        cell_size: 1.0477378964424133e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 134217728,
        matrix_height: 67108864,
        variable_matrix_widths: &gnosis_widths::<50>(),
    },
    TileMatrixDef {
        id: "26",
        scale_denominator: 2.0827437342283_f64,
        cell_size: 5.238689482212067e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 268435456,
        matrix_height: 134217728,
        variable_matrix_widths: &gnosis_widths::<52>(),
    },
    TileMatrixDef {
        id: "27",
        scale_denominator: 1.0413718671142_f64,
        cell_size: 2.6193447411060333e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 536870912,
        matrix_height: 268435456,
        variable_matrix_widths: &gnosis_widths::<54>(),
    },
    TileMatrixDef {
        id: "28",
        scale_denominator: 0.5206859335571_f64,
        cell_size: 1.3096723705530167e-09_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1073741824,
        matrix_height: 536870912,
        variable_matrix_widths: &gnosis_widths::<56>(),
    },
];

const MATRICES_LINZANTARTICAMAPTILEGRID: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 409600000.0_f64,
        cell_size: 114687.99999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 204800000.0_f64,
        cell_size: 57343.99999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 102400000.0_f64,
        cell_size: 28671.999999999996_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 51200000.0_f64,
        cell_size: 14335.999999999998_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 25600000.0_f64,
        cell_size: 7167.999999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 7,
        matrix_height: 7
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 12800000.0_f64,
        cell_size: 3583.9999999999995_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 13,
        matrix_height: 13
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 6400000.0_f64,
        cell_size: 1791.9999999999998_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 26,
        matrix_height: 26
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 3200000.0_f64,
        cell_size: 895.9999999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 52,
        matrix_height: 52
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 1600000.0_f64,
        cell_size: 447.99999999999994_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 104,
        matrix_height: 104
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 800000.0_f64,
        cell_size: 223.99999999999997_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 207,
        matrix_height: 207
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 400000.0_f64,
        cell_size: 111.99999999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 413,
        matrix_height: 413
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 200000.0_f64,
        cell_size: 55.99999999999999_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 826,
        matrix_height: 826
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 100000.0_f64,
        cell_size: 27.999999999999996_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1652,
        matrix_height: 1652
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 50000.0_f64,
        cell_size: 13.999999999999998_f64,
        origin_x: -918457.73_f64,
        origin_y: 6918457.73_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 3303,
        matrix_height: 3303
    },
];

const MATRICES_NZTM2000QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 139770566.007179_f64,
        cell_size: 39135.75848201011_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 69885283.0035895_f64,
        cell_size: 19567.879241005056_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 34942641.50179475_f64,
        cell_size: 9783.939620502528_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 17471320.750897374_f64,
        cell_size: 4891.969810251264_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 8735660.375448687_f64,
        cell_size: 2445.984905125632_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 4367830.1877243435_f64,
        cell_size: 1222.992452562816_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 2183915.0938621718_f64,
        cell_size: 611.496226281408_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 1091957.5469310859_f64,
        cell_size: 305.748113140704_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 545978.7734655429_f64,
        cell_size: 152.874056570352_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 272989.38673277147_f64,
        cell_size: 76.437028285176_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 136494.69336638573_f64,
        cell_size: 38.218514142588_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 68247.34668319287_f64,
        cell_size: 19.109257071294_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 34123.67334159643_f64,
        cell_size: 9.554628535647_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 17061.836670798217_f64,
        cell_size: 4.7773142678235_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 8530.918335399108_f64,
        cell_size: 2.38865713391175_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 4265.459167699554_f64,
        cell_size: 1.194328566955875_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 2132.729583849777_f64,
        cell_size: 0.5971642834779375_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 1066.3647919248886_f64,
        cell_size: 0.29858214173896874_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 533.1823959624443_f64,
        cell_size: 0.14929107086948437_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 266.59119798122214_f64,
        cell_size: 0.07464553543474219_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 133.29559899061107_f64,
        cell_size: 0.03732276771737109_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 66.64779949530553_f64,
        cell_size: 0.018661383858685546_f64,
        origin_x: -3260586.7284_f64,
        origin_y: 10438190.1652_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 2097152
    },
];

// The Arctic and Antarctic UPS grids use identical matrix coordinates in their respective CRSes.
const MATRICES_UPS_WGS84_QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 458726544.4_f64,
        cell_size: 128443.4324_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 229363272.2_f64,
        cell_size: 64221.71621_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 114681636.1_f64,
        cell_size: 32110.85811_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 57340818.05_f64,
        cell_size: 16055.42905_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 28670409.02_f64,
        cell_size: 8027.714526_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 14335204.51_f64,
        cell_size: 4013.857263_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 7167602.256_f64,
        cell_size: 2006.928632_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 3583801.128_f64,
        cell_size: 1003.464316_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 1791900.564_f64,
        cell_size: 501.7321579_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 895950.282_f64,
        cell_size: 250.866079_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 447975.141_f64,
        cell_size: 125.4330395_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 223987.5705_f64,
        cell_size: 62.71651974_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 111993.7852_f64,
        cell_size: 31.35825987_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 55996.89262_f64,
        cell_size: 15.67912993_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 27998.44631_f64,
        cell_size: 7.839564967_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 13999.22316_f64,
        cell_size: 3.919782484_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 6999.611578_f64,
        cell_size: 1.959891242_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 3499.805789_f64,
        cell_size: 0.979945621_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 1749.902894_f64,
        cell_size: 0.48997281_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 874.9514472_f64,
        cell_size: 0.244986405_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 437.4757236_f64,
        cell_size: 0.122493203_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 218.7378618_f64,
        cell_size: 0.061246601_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 2097152
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 109.3689309_f64,
        cell_size: 0.030623301_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 4194304
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 54.68446545_f64,
        cell_size: 0.01531165_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 8388608
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 27.34223273_f64,
        cell_size: 0.007655825_f64,
        origin_x: -14440759.350252_f64,
        origin_y: 18440759.350252_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16777216,
        matrix_height: 16777216
    },
];

const MATRICES_UTM31WGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "1",
        scale_denominator: 279072704.500914_f64,
        cell_size: 78140.3572602559_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 139536352.250457_f64,
        cell_size: 39070.178630128_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 69768176.1252285_f64,
        cell_size: 19535.089315064_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 34884088.0626143_f64,
        cell_size: 9767.5446575319_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 17442044.0313071_f64,
        cell_size: 4883.772328766_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 8721022.01565356_f64,
        cell_size: 2441.886164383_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 4360511.00782678_f64,
        cell_size: 1220.9430821915_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 2180255.50391339_f64,
        cell_size: 610.471541095749_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 1090127.7519567_f64,
        cell_size: 305.235770547875_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 545063.875978348_f64,
        cell_size: 152.617885273937_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 272531.937989174_f64,
        cell_size: 76.3089426369687_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 136265.968994587_f64,
        cell_size: 38.1544713184843_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 68132.9844972935_f64,
        cell_size: 19.0772356592422_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 34066.4922486467_f64,
        cell_size: 9.53861782962109_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 17033.2461243234_f64,
        cell_size: 4.76930891481054_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 8516.62306216168_f64,
        cell_size: 2.38465445740527_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 4258.31153108084_f64,
        cell_size: 1.19232722870264_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 2129.15576554042_f64,
        cell_size: 0.596163614351318_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 1064.57788277021_f64,
        cell_size: 0.298081807175659_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 532.288941385105_f64,
        cell_size: 0.149040903587829_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 266.144470692553_f64,
        cell_size: 0.0745204517939147_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 2097152
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 133.072235346276_f64,
        cell_size: 0.0372602258969574_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 4194304
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 66.5361176731382_f64,
        cell_size: 0.0186301129484787_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 8388608
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 33.2680588365691_f64,
        cell_size: 0.00931505647423934_f64,
        origin_x: -9501965.72931276_f64,
        origin_y: 20003931.4586255_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 16777216
    },
];

// WGS1984Quad and WorldCRS84Quad share these lon/lat matrices. Each TMS declares its own axis order.
const MATRICES_GEOGRAPHIC_WGS84_QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 279541132.014358_f64,
        cell_size: 0.703125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 139770566.007179_f64,
        cell_size: 0.3515625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 69885283.0035897_f64,
        cell_size: 0.17578125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 34942641.5017948_f64,
        cell_size: 0.087890625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 17471320.7508974_f64,
        cell_size: 0.0439453125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 8735660.37544871_f64,
        cell_size: 0.02197265625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 4367830.18772435_f64,
        cell_size: 0.010986328125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 2183915.09386217_f64,
        cell_size: 0.0054931640625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 1091957.54693108_f64,
        cell_size: 0.00274658203125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 545978.773465544_f64,
        cell_size: 0.001373291015625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 272989.386732772_f64,
        cell_size: 0.0006866455078125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 136494.693366386_f64,
        cell_size: 0.00034332275390625_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 68247.346683193_f64,
        cell_size: 0.000171661376953125_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 34123.6733415964_f64,
        cell_size: 8.58306884765625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 17061.8366707982_f64,
        cell_size: 4.291534423828125e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 8530.91833539913_f64,
        cell_size: 2.1457672119140625e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 4265.45916769956_f64,
        cell_size: 1.0728836059570312e-05_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 2132.72958384978_f64,
        cell_size: 5.364418029785156e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 1066.36479192489_f64,
        cell_size: 2.682209014892578e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 533.182395962445_f64,
        cell_size: 1.341104507446289e-06_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 266.591197981222_f64,
        cell_size: 6.705522537231445e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 133.295598990611_f64,
        cell_size: 3.3527612686157227e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 2097152
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 66.6477994953056_f64,
        cell_size: 1.6763806343078613e-07_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 4194304
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 33.3238997476528_f64,
        cell_size: 8.381903171539307e-08_f64,
        origin_x: -180.0_f64,
        origin_y: 90.0_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16777216,
        matrix_height: 8388608
    },
];

const MATRICES_WEBMERCATORQUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 559082264.0287178_f64,
        cell_size: 156543.03392804097_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 279541132.0143589_f64,
        cell_size: 78271.51696402048_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 139770566.00717944_f64,
        cell_size: 39135.75848201024_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 69885283.00358972_f64,
        cell_size: 19567.87924100512_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 34942641.50179486_f64,
        cell_size: 9783.93962050256_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 17471320.75089743_f64,
        cell_size: 4891.96981025128_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 8735660.375448715_f64,
        cell_size: 2445.98490512564_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 4367830.1877243575_f64,
        cell_size: 1222.99245256282_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 2183915.0938621787_f64,
        cell_size: 611.49622628141_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 1091957.5469310894_f64,
        cell_size: 305.748113140705_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 545978.7734655447_f64,
        cell_size: 152.8740565703525_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 272989.38673277234_f64,
        cell_size: 76.43702828517625_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 136494.69336638617_f64,
        cell_size: 38.21851414258813_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 68247.34668319309_f64,
        cell_size: 19.109257071294063_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 34123.67334159654_f64,
        cell_size: 9.554628535647032_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 17061.83667079827_f64,
        cell_size: 4.777314267823516_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 8530.918335399136_f64,
        cell_size: 2.388657133911758_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 4265.459167699568_f64,
        cell_size: 1.194328566955879_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 2132.729583849784_f64,
        cell_size: 0.5971642834779395_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 1066.364791924892_f64,
        cell_size: 0.29858214173896974_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 533.182395962446_f64,
        cell_size: 0.14929107086948487_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 266.591197981223_f64,
        cell_size: 0.07464553543474244_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 2097152
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 133.2955989906115_f64,
        cell_size: 0.03732276771737122_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 4194304
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 66.64779949530575_f64,
        cell_size: 0.01866138385868561_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 8388608
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 33.323899747652874_f64,
        cell_size: 0.009330691929342804_f64,
        origin_x: -20037508.342789244_f64,
        origin_y: 20037508.342789244_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16777216,
        matrix_height: 16777216
    },
];

const MATRICES_WORLDMERCATORWGS84QUAD: &[TileMatrixDef] = fixed_width_matrices![
    TileMatrixDef {
        id: "0",
        scale_denominator: 559082264.028717_f64,
        cell_size: 156543.03392804062_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1,
        matrix_height: 1
    },
    TileMatrixDef {
        id: "1",
        scale_denominator: 279541132.014358_f64,
        cell_size: 78271.51696402031_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2,
        matrix_height: 2
    },
    TileMatrixDef {
        id: "2",
        scale_denominator: 139770566.007179_f64,
        cell_size: 39135.758482010155_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4,
        matrix_height: 4
    },
    TileMatrixDef {
        id: "3",
        scale_denominator: 69885283.0035897_f64,
        cell_size: 19567.879241005077_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8,
        matrix_height: 8
    },
    TileMatrixDef {
        id: "4",
        scale_denominator: 34942641.5017948_f64,
        cell_size: 9783.939620502539_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16,
        matrix_height: 16
    },
    TileMatrixDef {
        id: "5",
        scale_denominator: 17471320.7508974_f64,
        cell_size: 4891.969810251269_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32,
        matrix_height: 32
    },
    TileMatrixDef {
        id: "6",
        scale_denominator: 8735660.37544871_f64,
        cell_size: 2445.9849051256347_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 64,
        matrix_height: 64
    },
    TileMatrixDef {
        id: "7",
        scale_denominator: 4367830.18772435_f64,
        cell_size: 1222.9924525628173_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 128,
        matrix_height: 128
    },
    TileMatrixDef {
        id: "8",
        scale_denominator: 2183915.09386217_f64,
        cell_size: 611.4962262814087_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 256,
        matrix_height: 256
    },
    TileMatrixDef {
        id: "9",
        scale_denominator: 1091957.54693108_f64,
        cell_size: 305.74811314070433_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 512,
        matrix_height: 512
    },
    TileMatrixDef {
        id: "10",
        scale_denominator: 545978.773465544_f64,
        cell_size: 152.87405657035217_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1024,
        matrix_height: 1024
    },
    TileMatrixDef {
        id: "11",
        scale_denominator: 272989.386732772_f64,
        cell_size: 76.43702828517608_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2048,
        matrix_height: 2048
    },
    TileMatrixDef {
        id: "12",
        scale_denominator: 136494.693366386_f64,
        cell_size: 38.21851414258804_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4096,
        matrix_height: 4096
    },
    TileMatrixDef {
        id: "13",
        scale_denominator: 68247.346683193_f64,
        cell_size: 19.10925707129402_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8192,
        matrix_height: 8192
    },
    TileMatrixDef {
        id: "14",
        scale_denominator: 34123.6733415964_f64,
        cell_size: 9.55462853564701_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16384,
        matrix_height: 16384
    },
    TileMatrixDef {
        id: "15",
        scale_denominator: 17061.8366707982_f64,
        cell_size: 4.777314267823505_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 32768,
        matrix_height: 32768
    },
    TileMatrixDef {
        id: "16",
        scale_denominator: 8530.91833539913_f64,
        cell_size: 2.3886571339117526_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 65536,
        matrix_height: 65536
    },
    TileMatrixDef {
        id: "17",
        scale_denominator: 4265.45916769956_f64,
        cell_size: 1.1943285669558763_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 131072,
        matrix_height: 131072
    },
    TileMatrixDef {
        id: "18",
        scale_denominator: 2132.72958384978_f64,
        cell_size: 0.5971642834779382_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 262144,
        matrix_height: 262144
    },
    TileMatrixDef {
        id: "19",
        scale_denominator: 1066.36479192489_f64,
        cell_size: 0.2985821417389691_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 524288,
        matrix_height: 524288
    },
    TileMatrixDef {
        id: "20",
        scale_denominator: 533.182395962445_f64,
        cell_size: 0.14929107086948454_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 1048576,
        matrix_height: 1048576
    },
    TileMatrixDef {
        id: "21",
        scale_denominator: 266.591197981222_f64,
        cell_size: 0.07464553543474227_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 2097152,
        matrix_height: 2097152
    },
    TileMatrixDef {
        id: "22",
        scale_denominator: 133.295598990611_f64,
        cell_size: 0.037322767717371134_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 4194304,
        matrix_height: 4194304
    },
    TileMatrixDef {
        id: "23",
        scale_denominator: 66.6477994953056_f64,
        cell_size: 0.018661383858685567_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 8388608,
        matrix_height: 8388608
    },
    TileMatrixDef {
        id: "24",
        scale_denominator: 33.3238997476528_f64,
        cell_size: 0.009330691929342784_f64,
        origin_x: -20037508.3427892_f64,
        origin_y: 20037508.3427892_f64,
        tile_width: 256,
        tile_height: 256,
        matrix_width: 16777216,
        matrix_height: 16777216
    },
];

/// All 13 built-in OGC TileMatrixSet 2.0 definitions.
pub const ALL_TMS: &[TmsDef] = &[
    TmsDef::new(
        "CDB1GlobalGrid",
        "CDB 1 Global Grid",
        "http://www.opengis.net/def/crs/EPSG/0/4326",
        4326,
        ["Lat", "Lon"],
        true,
        MATRICES_CDB1GLOBALGRID,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/CDB1GlobalGrid"),
    TmsDef::new(
        "CanadianNAD83_LCC",
        "Lambert conformal conic NAD83 for Canada",
        "http://www.opengis.net/def/crs/EPSG/0/3978",
        3978,
        ["E", "N"],
        false,
        MATRICES_CANADIANNAD83_LCC,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/CanadianNAD83_LCC"),
    TmsDef::new(
        "EuropeanETRS89_LAEAQuad",
        "Lambert Azimuthal Equal Area ETRS89 for Europe",
        "http://www.opengis.net/def/crs/EPSG/0/3035",
        3035,
        ["Y", "X"],
        true,
        MATRICES_EUROPEANETRS89_LAEAQUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/EuropeanETRS89_LAEAQuad"),
    TmsDef::new(
        "GNOSISGlobalGrid",
        "GNOSIS Global Grid",
        "http://www.opengis.net/def/crs/EPSG/0/4326",
        4326,
        ["Lat", "Lon"],
        true,
        MATRICES_GNOSISGLOBALGRID,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/GNOSISGlobalGrid")
    .with_well_known_scale_set("http://www.opengis.net/def/wkss/OGC/1.0/GoogleCRS84Quad"),
    TmsDef::new(
        "LINZAntarticaMapTilegrid",
        "LINZ Antarctic Map Tile Grid (Ross Sea Region)",
        "urn:ogc:def:crs:EPSG::5482",
        5482,
        ["Y", "X"],
        true,
        MATRICES_LINZANTARTICAMAPTILEGRID,
    ),
    TmsDef::new(
        "NZTM2000Quad",
        "LINZ NZTM2000Quad Map Tile Grid",
        "urn:ogc:def:crs:EPSG::2193",
        2193,
        ["Y", "X"],
        true,
        MATRICES_NZTM2000QUAD,
    ),
    TmsDef::new(
        "UPSAntarcticWGS84Quad",
        "Universal Polar Stereographic WGS 84 Quad for Antarctic",
        "http://www.opengis.net/def/crs/EPSG/0/5042",
        5042,
        ["E", "N"],
        false,
        MATRICES_UPS_WGS84_QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/UPSAntarcticWGS84Quad"),
    TmsDef::new(
        "UPSArcticWGS84Quad",
        "Universal Polar Stereographic WGS 84 Quad for Arctic",
        "http://www.opengis.net/def/crs/EPSG/0/5041",
        5041,
        ["E", "N"],
        false,
        MATRICES_UPS_WGS84_QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/UPSArcticWGS84Quad"),
    TmsDef::new(
        "UTM31WGS84Quad",
        "Universal Transverse Mercator Zone 31 WGS84 Quad",
        "http://www.opengis.net/def/crs/EPSG/0/32631",
        32631,
        ["E", "N"],
        false,
        MATRICES_UTM31WGS84QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/UTM31WGS84Quad"),
    TmsDef::new(
        "WGS1984Quad",
        "EPSG:4326 for the World",
        "http://www.opengis.net/def/crs/EPSG/0/4326",
        4326,
        ["Lat", "Lon"],
        true,
        MATRICES_GEOGRAPHIC_WGS84_QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/WorldCRS84Quad")
    .with_well_known_scale_set("http://www.opengis.net/def/wkss/OGC/1.0/GoogleCRS84Quad"),
    TmsDef::new(
        "WebMercatorQuad",
        "Google Maps Compatible for the World",
        "http://www.opengis.net/def/crs/EPSG/0/3857",
        3857,
        ["X", "Y"],
        false,
        MATRICES_WEBMERCATORQUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/WebMercatorQuad")
    .with_well_known_scale_set("http://www.opengis.net/def/wkss/OGC/1.0/GoogleMapsCompatible"),
    TmsDef::new(
        "WorldCRS84Quad",
        "CRS84 for the World",
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        4326,
        ["Lon", "Lat"],
        false,
        MATRICES_GEOGRAPHIC_WGS84_QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/WorldCRS84Quad")
    .with_well_known_scale_set("http://www.opengis.net/def/wkss/OGC/1.0/GoogleCRS84Quad"),
    TmsDef::new(
        "WorldMercatorWGS84Quad",
        "World Mercator WGS84 (ellipsoid)",
        "http://www.opengis.net/def/crs/EPSG/0/3395",
        3395,
        ["E", "N"],
        false,
        MATRICES_WORLDMERCATORWGS84QUAD,
    )
    .with_uri("http://www.opengis.net/def/tilematrixset/OGC/1.0/WorldMercatorWGS84Quad")
    .with_well_known_scale_set("http://www.opengis.net/def/wkss/OGC/1.0/WorldMercatorWGS84"),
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

/// A matrix and the set defining its geometry. Metadata is available through Deref.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedMatrix<'a> {
    tms: &'a TmsDef,
    definition: &'a TileMatrixDef,
}

impl std::ops::Deref for ResolvedMatrix<'_> {
    type Target = TileMatrixDef;
    fn deref(&self) -> &Self::Target {
        self.definition
    }
}

impl<'a> ResolvedMatrix<'a> {
    pub fn tms(self) -> &'a TmsDef {
        self.tms
    }
    pub fn definition(self) -> &'a TileMatrixDef {
        self.definition
    }

    /// Nominal span, before row-specific column coalescence.
    pub fn tile_span(self) -> [f64; 2] {
        self.tms.matrix_tile_span(self.definition)
    }

    /// Upper left corner and size in native CRS units, including coalescence.
    pub fn tile_origin_span(self, x: u32, y: u32) -> Option<(f64, f64, f64, f64)> {
        if u64::from(x) >= self.matrix_width || u64::from(y) >= self.matrix_height {
            return None;
        }
        let [sx, sy] = self.tile_span();
        let (_, stride) = self.band_at(y.into());
        let left = self.origin_x + f64::from(x - x % stride) * sx;
        let top = self.origin_y - f64::from(y) * sy;
        Some((left, top, sx * f64::from(stride), sy))
    }

    pub fn tile_bounds(self, x: u32, y: u32) -> Option<[f64; 4]> {
        self.buffered_tile_bounds(x, y, 0.0, self.tile_width)
    }

    pub fn buffered_tile_bounds(
        self,
        x: u32,
        y: u32,
        buffer: f32,
        tile_size: u32,
    ) -> Option<[f64; 4]> {
        // A negative buffer of half the tile or more would collapse or invert the bounds.
        if tile_size == 0 || !buffer.is_finite() || 2.0 * f64::from(buffer) <= -f64::from(tile_size)
        {
            return None;
        }
        let (tile_min_x, tile_max_y, span_x, span_y) = self.tile_origin_span(x, y)?;
        let pad_x = span_x * (buffer as f64 / tile_size as f64);
        let pad_y = span_y * (buffer as f64 / tile_size as f64);
        let min_x = tile_min_x - pad_x;
        let max_x = min_x + span_x + 2.0 * pad_x;
        let max_y = tile_max_y + pad_y;
        let min_y = max_y - span_y - 2.0 * pad_y;
        Some([min_x, min_y, max_x, max_y])
    }

    pub fn tile_limits_for_wgs84_bounds(self, bounds: [f64; 4]) -> (u64, u64, u64, u64) {
        self.tms
            .tile_limits_for_wgs84_bounds(self.definition, bounds)
    }
}

/// Compute a tile origin and size on a resolved matrix.
pub fn tile_origin_span(m: ResolvedMatrix<'_>, x: u32, y: u32) -> Option<(f64, f64, f64, f64)> {
    m.tile_origin_span(x, y)
}

fn latitude_limit(crs: &CrsModel) -> f64 {
    if *crs == CrsModel::WEB_MERCATOR {
        cogzilla_proj::WEB_MERCATOR_MAX_LAT
    } else if *crs == CrsModel::WORLD_MERCATOR {
        // Inverse ellipsoidal Mercator at northing pi * WGS84 semi-major axis.
        85.084_059_050_110_45
    } else {
        90.0
    }
}

/// Inward nudge in degrees applied to non-degenerate bbox edges, matching `morecantile`'s
/// `LL_EPSILON`, so an edge on a tile boundary does not pull in the neighbouring tile.
const LL_EPSILON: f64 = 1e-11;

fn nudge_inward(lo: f64, hi: f64) -> (f64, f64) {
    if hi - lo > 2.0 * LL_EPSILON {
        (lo + LL_EPSILON, hi - LL_EPSILON)
    } else {
        (lo, hi)
    }
}

/// Lon/lat point where the projection is singular, mapping to the whole edge of its domain. A
/// bbox containing it projects onto everything outside the image of its perimeter.
fn singular_point(crs: &CrsModel) -> Option<(f64, f64)> {
    let Projection::Laea(p) = crs.projection() else {
        return None;
    };
    let (_, lat0) = crs.to_lonlat_deg_raw(p.false_easting(), p.false_northing());
    Some((p.lon0_deg() + 180.0, -lat0))
}

/// Clip a circular interval to a geographic matrix's longitude domain.
/// Visiting copies in ascending order lets us join pieces at the antimeridian.
fn geographic_intersections(
    bounds: [Option<[f64; 4]>; 2],
    start: f64,
    end: f64,
) -> [Option<[f64; 4]>; 2] {
    let mut result: [Option<[f64; 4]>; 2] = [None, None];
    let mut last = 0;
    for shift in [-360.0, 0.0, 360.0] {
        for [west, south, east, north] in bounds.into_iter().flatten() {
            let left = (west + shift).max(start);
            let right = (east + shift).min(end);
            if left > right || (left == right && west != east) {
                continue;
            }
            if let Some(prev) = &mut result[last] {
                if left <= prev[2] || last == 1 {
                    prev[1] = prev[1].min(south);
                    prev[2] = prev[2].max(right);
                    prev[3] = prev[3].max(north);
                    continue;
                }
                last += 1;
            }
            result[last] = Some([left, south, right, north]);
            if west == east {
                return result;
            }
        }
    }
    result
}

// Edges nudged inward by `LL_EPSILON` still count as passing through the singular point.
fn contains_singular_point(crs: &CrsModel, [w, s, e, n]: [f64; 4]) -> bool {
    let tol = 2.0 * LL_EPSILON;
    singular_point(crs).is_some_and(|(lon, lat)| {
        let lon = (lon + 180.0).rem_euclid(360.0) - 180.0;
        (s - tol..=n + tol).contains(&lat)
            && [lon - 360.0, lon, lon + 360.0]
                .iter()
                .any(|l| (w - tol..=e + tol).contains(l))
    })
}

/// `pure-proj`'s Transverse Mercator forward returns NaN beyond `|dlon| > 1.32` or `|eta| > 2.07`
/// (`asinh(tan(1.32)) ≈ 2.0706 > 2.07` at the equator), well short of its singular points 90
/// degrees from the central meridian. `1.30` rad stays strictly inside `MAX_ETA` at all latitudes.
const TM_MAX_DLON_RAD: f64 = 1.30;
const TM_MAX_LAT_RAD: f64 = 1.56;

/// Intersect `[w, s, e, n]` (with `w <= e` in `-180..=180`) with the Transverse Mercator
/// forward domain around `lon0`, which may straddle the antimeridian.
fn tm_domain_pieces(lon0: f64, [w, s, e, n]: [f64; 4]) -> [Option<[f64; 4]>; 2] {
    // Stay a hair inside so radian conversion cannot round a domain edge outside.
    let half = TM_MAX_DLON_RAD.to_degrees() - 1e-9;
    let max_lat = TM_MAX_LAT_RAD.to_degrees() - 1e-9;
    let (s, n) = (s.max(-max_lat), n.min(max_lat));
    let lon0 = (lon0 + 180.0).rem_euclid(360.0) - 180.0;
    let mut pieces = [-360.0, 0.0, 360.0].into_iter().filter_map(|shift| {
        let (lo, hi) = (w.max(lon0 + shift - half), e.min(lon0 + shift + half));
        (lo <= hi && s <= n).then_some([lo, s, hi, n])
    });
    [pieces.next(), pieces.next()]
}

/// Clip segment `a`-`b` to `[x0, y0, x1, y1]` (Liang-Barsky), returning the clipped endpoints.
fn clip_segment(
    a: (f64, f64),
    b: (f64, f64),
    [x0, y0, x1, y1]: [f64; 4],
) -> Option<[(f64, f64); 2]> {
    if ![a.0, a.1, b.0, b.1].iter().all(|v| v.is_finite()) {
        return None;
    }
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-dx, a.0 - x0),
        (dx, x1 - a.0),
        (-dy, a.1 - y0),
        (dy, y1 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    (t0 <= t1).then_some([
        (a.0 + t0 * dx, a.1 + t0 * dy),
        (a.0 + t1 * dx, a.1 + t1 * dy),
    ])
}

/// Projected bounds of the part of `grid` covered by the WGS84 bbox `[w, s, e, n]`, which
/// contains a singular point of `crs`, or `None` if they are disjoint.
///
/// Such a bbox projects onto everything outside the image of its perimeter, so the perimeter's
/// own bounds can enclose a grid the bbox never reaches. The covered part's boundary is the
/// perimeter's image inside the grid plus the grid edges whose inverse lies in the bbox.
fn singular_bounds(
    crs: &CrsModel,
    [w, s, e, n]: [f64; 4],
    [span_x, span_y]: [f64; 2],
    grid: [f64; 4],
) -> Option<[f64; 4]> {
    let tile_span = span_x.min(span_y);
    let [gx0, gy0, gx1, gy1] = grid;
    let in_grid = |(x, y): (f64, f64)| (gx0..=gx1).contains(&x) && (gy0..=gy1).contains(&y);
    let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
    let (mut pad_x, mut pad_y) = (0.0_f64, 0.0_f64);
    let deviation = |[a, mid, b]: [(f64, f64); 3]| {
        let d = (
            (mid.0 - a.0.midpoint(b.0)).abs(),
            (mid.1 - a.1.midpoint(b.1)).abs(),
        );
        (d.0.is_finite() && d.1.is_finite()).then_some(d)
    };
    let corners = [(w, s), (e, s), (e, n), (w, n)];
    for i in 0..4 {
        let (x0, y0) = corners[i];
        let (x1, y1) = corners[(i + 1) % 4];
        let sample = |t: f64| crs.from_lonlat_deg_raw(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
        // Samples at or next to the singular point project to no finite position or jump
        // across the plane, so refinement there can stop short of the tolerance.
        let mut steps = 8_u32;
        let points = loop {
            let points: Vec<_> = (0..=2 * steps)
                .map(|k| sample(f64::from(k) / f64::from(2 * steps)))
                .collect();
            let worst = points
                .windows(3)
                .step_by(2)
                .filter_map(|t| deviation([t[0], t[1], t[2]]))
                .fold(0.0_f64, |m, (dx, dy)| m.max(dx).max(dy));
            if worst <= tile_span / 256.0 || steps == 4096 {
                break points;
            }
            steps *= 2;
        };
        for t in points.windows(3).step_by(2) {
            match deviation([t[0], t[1], t[2]]) {
                // Trust chords only where they follow the curve.
                Some((dx, dy)) if dx.max(dy) <= tile_span => {
                    pad_x = pad_x.max(dx);
                    pad_y = pad_y.max(dy);
                    for (a, b) in [(t[0], t[1]), (t[1], t[2])] {
                        if let Some(clipped) = clip_segment(a, b, grid) {
                            clipped.into_iter().for_each(|p| acc.push_point(Some(p)));
                        }
                    }
                }
                _ => t
                    .iter()
                    .filter(|&&p| in_grid(p))
                    .for_each(|&p| acc.push_point(Some(p))),
            }
        }
    }
    // Sample the grid edges just inside the grid, a few points per tile on small matrices.
    let stations = |span: f64, lo: f64, hi: f64| {
        let tiles = ((hi - lo) / span).round().max(1.0);
        let inset = 1e-3 * span;
        let count = (3.0 * tiles).min(192.0) as u32;
        (0..=count).map(move |k| {
            (lo + (hi - lo) * f64::from(k) / f64::from(count)).clamp(lo + inset, hi - inset)
        })
    };
    let (inset_x, inset_y) = (1e-3 * span_x, 1e-3 * span_y);
    let horizontal =
        stations(span_x, gx0, gx1).flat_map(|x| [(x, gy0 + inset_y), (x, gy1 - inset_y)]);
    let vertical =
        stations(span_y, gy0, gy1).flat_map(|y| [(gx0 + inset_x, y), (gx1 - inset_x, y)]);
    for (x, y) in horizontal.chain(vertical) {
        let (lon, lat) = crs.to_lonlat_deg_raw(x, y);
        let (rx, ry) = crs.from_lonlat_deg_raw(lon, lat);
        let in_lon = [lon - 360.0, lon, lon + 360.0]
            .iter()
            .any(|l| (w..=e).contains(l));
        if in_lon
            && (s..=n).contains(&lat)
            && (rx - x).abs() <= inset_x
            && (ry - y).abs() <= inset_y
        {
            acc.push_point(Some((x, y)));
        }
    }
    acc.is_valid().then_some([
        acc.min_x - pad_x,
        acc.min_y - pad_y,
        acc.max_x + pad_x,
        acc.max_y + pad_y,
    ])
}

/// Bounds in `crs` of the WGS84 bbox `[w, s, e, n]`, refined to 1/256 of the smaller of the
/// nominal tile spans `[span_x, span_y]`. `grid` is the matrix extent
/// `[min_x, min_y, max_x, max_y]`, used when the bbox contains a singular point.
fn projected_bounds(
    crs: &CrsModel,
    bbox: [f64; 4],
    spans: [f64; 2],
    grid: [f64; 4],
) -> Option<[f64; 4]> {
    let Projection::TransverseMercator(tm) = crs.projection() else {
        return domain_bounds(crs, bbox, spans, grid);
    };
    tm_domain_pieces(tm.lon0_deg(), bbox)
        .into_iter()
        .flatten()
        .filter_map(|piece| domain_bounds(crs, piece, spans, grid))
        .reduce(|a, b| {
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]
        })
}

/// [`projected_bounds`] for a bbox inside the forward domain of `crs`.
fn domain_bounds(
    crs: &CrsModel,
    [w, s, e, n]: [f64; 4],
    spans: [f64; 2],
    grid: [f64; 4],
) -> Option<[f64; 4]> {
    let tile_span = spans[0].min(spans[1]);
    let corners = [(w, s), (e, s), (e, n), (w, n)];
    let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
    if let Projection::PolarStereographic(ps) = crs.projection()
        && crs.datum_bridge().is_wgs84()
    {
        // Parallels are circular arcs. Their x/y extrema are quarter turns from lon0.
        let lon0 = ps.lon0_deg();
        // The bounding box of a full ring includes its empty interior.
        // Reject rings whose radii cannot reach any part of the matrix.
        let (ox, oy) = (ps.false_easting(), ps.false_northing());
        let radius = |lat| {
            let (x, y) = crs.from_lonlat_deg_raw(lon0, lat);
            (x - ox).hypot(y - oy)
        };
        let (rs, rn) = (radius(s), radius(n));
        let [left, bottom, right, top] = grid;
        let nearest = (left - ox)
            .max(ox - right)
            .max(0.0)
            .hypot((bottom - oy).max(oy - top).max(0.0));
        let farthest = (left - ox)
            .abs()
            .max((right - ox).abs())
            .hypot((bottom - oy).abs().max((top - oy).abs()));
        if (rs > farthest && rn > farthest) || (rs < nearest && rn < nearest) {
            return None;
        }
        let start = ((w - lon0) / 90.0).ceil() as i32;
        let end = ((e - lon0) / 90.0).floor() as i32;
        let meridians = (start..=end).map(|k| lon0 + 90.0 * f64::from(k));
        for lon in [w, e].into_iter().chain(meridians) {
            for lat in [s, n] {
                acc.push_point(Some(crs.from_lonlat_deg_raw(lon, lat)));
            }
            if !acc.all_ok {
                acc.push_point(Some(crs.from_lonlat_deg_raw(lon, s.midpoint(n))));
            }
        }
        if !acc.is_valid() {
            return None;
        }
        let mut bounds = acc.bounds();
        if !acc.all_ok {
            // At the opposite pole the outer radius is unbounded. Extend only
            // the sides facing away from the projection origin.
            for (i, origin) in [ps.false_easting(), ps.false_northing()]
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
    if contains_singular_point(crs, [w, s, e, n]) {
        return singular_bounds(crs, [w, s, e, n], spans, grid);
    }
    for (lon, lat) in corners {
        acc.push_point(Some(crs.from_lonlat_deg_raw(lon, lat)));
    }
    if ![
        CrsModel::WGS84,
        CrsModel::WEB_MERCATOR,
        CrsModel::WORLD_MERCATOR,
    ]
    .contains(crs)
    {
        // Refine until the projected midpoint deviates from its chord by at most
        // 1/256 of a tile. Pad by the measured deviation between samples.
        let (mut pad_x, mut pad_y) = (0.0_f64, 0.0_f64);
        for i in 0..4 {
            let (x0, y0) = corners[i];
            let (x1, y1) = corners[(i + 1) % 4];
            let sample = |t: f64| crs.from_lonlat_deg_raw(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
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
                // An unresolved edge can span the grid.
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
    // Near the LAEA antipode the perimeter wraps around the grid, so its bounds can
    // enclose a grid the bbox never reaches. Clip to the grid once they leave it.
    let [gx0, gy0, gx1, gy1] = grid;
    if singular_point(crs).is_some()
        && (!acc.all_ok || acc.min_x < gx0 || acc.min_y < gy0 || acc.max_x > gx1 || acc.max_y > gy1)
    {
        return singular_bounds(crs, [w, s, e, n], spans, grid);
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
    /// Authoritative nominal tile span `[span_x, span_y]` in native CRS units, before column
    /// coalescence.
    ///
    /// For global grids whose full-world extent is fixed by definition, deriving the span from
    /// the authoritative extent and matrix dimensions avoids cumulative drift from rounded
    /// decimal `cellSize` values in published OGC TileMatrixSet definitions.
    pub(crate) fn matrix_tile_span(&self, m: &TileMatrixDef) -> [f64; 2] {
        if m.matrix_width > 0 && m.matrix_height > 0 {
            match self.id {
                "WorldCRS84Quad" | "WGS1984Quad" | "CDB1GlobalGrid" | "GNOSISGlobalGrid" => {
                    return [
                        360.0 / m.matrix_width as f64,
                        180.0 / m.matrix_height as f64,
                    ];
                }
                "WebMercatorQuad" | "WorldMercatorWGS84Quad" => {
                    return [
                        (-2.0 * m.origin_x) / m.matrix_width as f64,
                        (2.0 * m.origin_y) / m.matrix_height as f64,
                    ];
                }
                _ => {}
            }
        }
        m.tile_span()
    }

    fn coverage(
        &self,
        m: &TileMatrixDef,
        crs: &CrsModel,
        [w, s, e, n]: [f64; 4],
        clamp_to_grid: bool,
    ) -> [Option<TileLimits>; 2] {
        let [sx, sy] = self.matrix_tile_span(m);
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
            // Half-open upper bound [lo, hi), except for degenerate point/line requests.
            let last = (hi.ceil() as u64).saturating_sub(1).clamp(first, end);
            (first, last)
        };
        let disjoint_axis = |lo: f64, hi: f64, limit: f64| {
            hi < 0.0 || lo > limit || (lo < hi && (hi <= 0.0 || lo >= limit))
        };
        let (s_in, n_in) = nudge_inward(s, n);
        // Nudge before splitting so an east edge a few ULPs past 180 does not wrap around.
        let (w_in, e_in) = if w <= e {
            nudge_inward(w, e)
        } else {
            let (w_in, e_in) = nudge_inward(w, e + 360.0);
            (w_in, e_in - 360.0)
        };
        let point = w == e && s == n;
        let Some(extent) = Wgs84Extent::from_bounds([w_in, s_in, e_in, n_in]) else {
            return [None, None];
        };
        let limits = |[left, bottom, right, top]: [f64; 4], [west, east]: [f64; 2]| {
            let (x0, x1) = (col(left, west), col(right, east));
            let (y0, y1) = (row(top, n), row(bottom, s));
            if !global
                && !clamp_to_grid
                && (disjoint_axis(x0, x1, m.matrix_width as f64)
                    || disjoint_axis(y0, y1, m.matrix_height as f64))
            {
                return None;
            }
            let (c0, c1) = indices(x0, x1, m.matrix_width);
            let (r0, r1) = indices(y0, y1, m.matrix_height);
            Some((c0, c1, r0, r1))
        };
        let grid = [
            m.origin_x,
            m.origin_y - sy * m.matrix_height as f64,
            m.origin_x + sx * m.matrix_width as f64,
            m.origin_y,
        ];
        let project = |[west, east]: [f64; 2]| {
            if point {
                let (x, y) = crs.from_lonlat_deg_raw(west, s);
                (x.is_finite() && y.is_finite()).then_some([x, y, x, y])
            } else {
                projected_bounds(crs, [west, s_in, east, n_in], [sx, sy], grid)
            }
        };
        let mut parts = extent.segments().into_iter();
        let spans = [parts.next(), parts.next()];
        if crs.is_geographic() && !global {
            let projected = spans.map(|span| project(span?));
            let native = geographic_intersections(projected, grid[0], grid[2]);
            let pieces = if clamp_to_grid && native[0].is_none() {
                projected
            } else {
                native
            };
            return pieces.map(|piece| {
                let bounds = piece?;
                limits(bounds, [bounds[0], bounds[2]])
            });
        }
        spans.map(|span| {
            let span = span?;
            limits(project(span)?, span)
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
        epsg: u32,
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
            well_known_scale_set: None,
            uri: None,
            matrices,
            zoom_index: build_zoom_index(matrices),
        }
    }

    /// Attach an OGC Well-Known Scale Set URI to this TileMatrixSet definition.
    pub const fn with_well_known_scale_set(mut self, well_known_scale_set: &'static str) -> Self {
        self.well_known_scale_set = Some(well_known_scale_set);
        self
    }

    /// Attach the registered OGC TileMatrixSet URI to this TileMatrixSet definition.
    pub const fn with_uri(mut self, uri: &'static str) -> Self {
        self.uri = Some(uri);
        self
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
    pub fn matrix(&self, z: u8) -> Option<ResolvedMatrix<'_>> {
        Some(ResolvedMatrix {
            tms: self,
            definition: self.matrix_definition(z)?,
        })
    }

    fn matrix_definition(&self, z: u8) -> Option<&'static TileMatrixDef> {
        if let Some(&slot) = self.zoom_index.get(z as usize) {
            return slot.and_then(|idx| self.matrices.get(idx));
        }
        self.matrices
            .iter()
            .find(|m| parse_ascii_u8(m.id) == Some(z))
    }

    /// Look up a tile matrix by its OGC string identifier (including negative IDs such as `"-10"`).
    #[inline]
    pub fn matrix_by_id(&self, id: &str) -> Option<ResolvedMatrix<'_>> {
        if let Some(z) = parse_ascii_u8(id) {
            return self.matrix(z);
        }
        self.resolved_matrices().find(|m| m.id == id)
    }

    /// All matrices in published order, including nonnumeric IDs.
    pub fn resolved_matrices(&self) -> impl Iterator<Item = ResolvedMatrix<'_>> {
        self.matrices.iter().map(|definition| ResolvedMatrix {
            tms: self,
            definition,
        })
    }

    /// Return `[minx, miny, maxx, maxy]` in the TMS's native CRS, expanded by `buffer` pixels on
    /// all 4 sides.
    ///
    /// Coordinates are always returned in `(x/lon, y/lat)` order regardless of
    /// [`Self::ordered_axes`] or [`Self::invert_axis`].
    pub fn tile_bounds(
        &self,
        z: u8,
        x: u32,
        y: u32,
        buffer: f32,
        tile_size: u32,
    ) -> Option<[f64; 4]> {
        self.matrix(z)?
            .buffered_tile_bounds(x, y, buffer, tile_size)
    }

    /// Return `[minx, miny, maxx, maxy]` for tile `(x, y)` in matrix `m`, expanded by `buffer`
    /// pixels on all 4 sides.
    ///
    /// Returns `None` when a negative `buffer` would shrink the tile to zero or inverted extent
    /// (`buffer <= -tile_size / 2`).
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
        ResolvedMatrix {
            tms: self,
            definition: m,
        }
        .buffered_tile_bounds(x, y, buffer, tile_size)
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
        let (col, _, row, _) = self.coverage(&m, &crs, [lon, lat, lon, lat], false)[0]?;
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
        Some(TileCoord::new(z, x, y))
    }

    /// Construct the native-resolution [`GeoBox`] for `tile` in this TileMatrixSet.
    ///
    /// Shorthand for `GeoBox::from_tms_tile(self, tile.z, tile.x, tile.y, None)`.
    #[inline]
    pub fn geobox(&self, tile: TileCoord) -> Result<GeoBox, TmsError> {
        GeoBox::from_tms_tile(self, tile.z(), tile.x(), tile.y(), None)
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
    pub fn tiles_covering_wgs84(&self, wgs84_bounds: [f64; 4], z: u8) -> Option<TileRangeIter> {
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
        let pieces = self.coverage(&m, &crs, wgs84_bounds, false);
        let mut pieces = pieces.into_iter().flatten();
        let Some((mut c0, mut c1, mut r0, mut r1)) = pieces.next() else {
            return Some(TileRangeIter::empty());
        };
        let mut second = None;
        if let Some((left, right, top, bottom)) = pieces.next() {
            r0 = r0.min(top);
            r1 = r1.max(bottom);
            if left > c1
                && (crs.is_geographic()
                    || matches!(crs, CrsModel::WEB_MERCATOR | CrsModel::WORLD_MERCATOR))
            {
                second = Some((left.try_into().ok()?, right.try_into().ok()?));
            } else {
                c0 = c0.min(left);
                c1 = c1.max(right);
            }
        }
        Some(TileRangeIter::from_spans(
            &m,
            (c0.try_into().ok()?, c1.try_into().ok()?),
            second,
            r0.try_into().ok()?,
            r1.try_into().ok()?,
        ))
    }

    /// Compute inclusive `(min_col, max_col, min_row, max_row)` tile index limits for
    /// `wgs84_bounds` `[min_lon, min_lat, max_lon, max_lat]` at a given tile matrix, clamped to
    /// the matrix grid. These limits enclose all covered tiles, including any gap at the
    /// antimeridian. Use [`Self::tiles_covering_wgs84`] to iterate the covered tiles.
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

    /// Compute `(minzoom, maxzoom)` for a raster in this TileMatrixSet, as `rio-tiler` does:
    /// both follow from the warped resolution and size, never from the file's own overviews.
    pub fn zoom_range_for_cog(
        &self,
        src_crs: &CrsModel,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
    ) -> (u8, u8) {
        // The last argument of these two is unused.
        if self.id == "WebMercatorQuad" {
            return src_crs.web_mercator_zoom_range(pixel_to_crs, width, height, 1.0);
        }
        if self.id == "WorldCRS84Quad" || self.id == "WGS1984Quad" {
            return src_crs.world_crs84_zoom_range(pixel_to_crs, width, height, 1.0);
        }
        let Ok(dst_crs) = self.crs_model() else {
            return (0, 22);
        };
        let wf = f64::from(width.max(1));
        let hf = f64::from(height.max(1));
        let (res, warp_w, warp_h) = if src_crs == &dst_crs {
            // Keep the affine axes continuous across the antimeridian.
            let dx = pixel_to_crs.a.hypot(pixel_to_crs.d);
            let dy = pixel_to_crs.b.hypot(pixel_to_crs.e);
            (dx.max(dy), wf, hf)
        } else {
            let project = |col: f64, row: f64| {
                let (x, y) = pixel_to_crs.forward(col, row);
                let (lon, lat) = src_crs.to_lonlat_deg_raw(x, y);
                let (dx, dy) = dst_crs.from_lonlat_deg_raw(lon, lat);
                (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
            };
            let half_world = if dst_crs.is_wgs84_degrees() {
                180.0
            } else {
                cogzilla_proj::ORIGIN_SHIFT
            };
            suggested_warp_grid(wf, hf, half_world, &project).unwrap_or_else(|| {
                // Seam or out-of-domain edges: measure the corner diagonal alone.
                let res = match (project(0.0, 0.0), project(wf, hf)) {
                    (Some((x0, y0)), Some((x1, y1))) => (x1 - x0).hypot(y1 - y0) / wf.hypot(hf),
                    _ => f64::NAN,
                };
                (res, wf, hf)
            })
        };
        let zooms = || {
            self.matrices
                .iter()
                .filter_map(|m| Some((m.id.parse::<u8>().ok()?, m.cell_size)))
        };
        let first_z = zooms().next().map_or(0, |(z, _)| z);
        let last_z = zooms().next_back().map_or(first_z, |(z, _)| z);
        if !res.is_finite() || res <= 0.0 {
            return (first_z, last_z.min(12).max(first_z));
        }
        // `morecantile.TileMatrixSet.zoom_for_res` with the "auto" strategy.
        let zoom_for_res = |target: f64| {
            let mut coarser: Option<(u8, f64)> = None;
            for (z, size) in zooms() {
                if (target - size).abs() / size <= 1e-8 {
                    return z;
                }
                if target > size {
                    return match coarser {
                        Some((cz, cs)) if cs / target < target / size => cz,
                        _ => z,
                    };
                }
                coarser = Some((z, size));
            }
            last_z
        };
        let tile_size = self
            .matrices
            .first()
            .map_or(256.0, |m| f64::from(m.tile_width));
        let level = max_overview_level(warp_w, warp_h, tile_size);
        let maxzoom = zoom_for_res(res);
        let minzoom = zoom_for_res(res * f64::from(1u32 << level)).min(maxzoom);
        (minzoom, maxzoom)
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
        let mut obj = serde_json::json!({
            "id": self.id,
            "title": self.title,
            "crs": self.crs_uri,
            "orderedAxes": self.ordered_axes,
            "tileMatrices": matrices,
        });
        if let Some(uri) = self.uri {
            obj["uri"] = serde_json::json!(uri);
        }
        if let Some(wkss) = self.well_known_scale_set {
            obj["wellKnownScaleSet"] = serde_json::json!(wkss);
        }
        obj
    }
}

/// Look up a built-in TileMatrixSet by `id` and serialize it as OGC TileMatrixSet 2.0 JSON.
pub fn get_tms_def_json(id: &str) -> Result<serde_json::Value, TmsError> {
    lookup_tms(id)
        .map(TmsDef::to_ogc_json)
        .ok_or_else(|| TmsError::UnknownTileMatrixSet(id.to_string()))
}

#[cfg(test)]
mod tests;
