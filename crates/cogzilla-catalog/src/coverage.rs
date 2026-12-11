//! Request sample grids, ISO/EWKB polygon extraction, and bitset coverage tracking.
//!
//! Used by `cogzilla-catalog`'s STAC-GeoParquet backend and downstream mosaic scanners
//! to stop scanning scenes as soon as every sample in the target window or bbox is covered.

pub type Ring = Vec<[f64; 2]>;
/// An outer ring and its holes; a point is inside when it is inside an odd number of rings.
pub type Polygon = Vec<Ring>;

/// The sample points of a request: `cols` by `rows` over the bounding box of its geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleGrid {
    pub cols: u32,
    pub rows: u32,
    /// Rows are evenly spaced in Web Mercator `y`, as a map tile's are, not in latitude.
    pub mercator_rows: bool,
}

impl SampleGrid {
    /// The largest side a grid may have.
    pub const MAX_SIDE: u32 = 4096;

    /// The grid for a picture of `width` by `height` pixels: five samples a side per pixel
    /// where that fits, else three, else one. An odd count puts a sample on each pixel
    /// centre. `None` for a picture too large to sample once per pixel.
    pub fn for_image(width: u32, height: u32, mercator_rows: bool) -> Option<Self> {
        let side = width.max(height);
        if width == 0 || height == 0 {
            return None;
        }
        let factor = [5u32, 3, 1]
            .into_iter()
            .find(|f| side.saturating_mul(*f) <= Self::MAX_SIDE)?;
        Some(Self {
            cols: width * factor,
            rows: height * factor,
            mercator_rows,
        })
    }
}

/// Result of decoding an ISO WKB / EWKB geometry's envelope and polygons in one checked pass.
#[cfg(feature = "parquet")]
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWkb {
    /// 2D `[xmin, ymin, xmax, ymax]` envelope, or `None` for a valid empty geometry.
    pub envelope: Option<[f64; 4]>,
    /// Extracted polygons (empty for non-polygonal geometries).
    pub polygons: Vec<Polygon>,
}

#[cfg(feature = "parquet")]
pub use parqour::wkb::WkbDecodeError;

#[cfg(feature = "parquet")]
use parqour::wkb::{WkbCoordIter, WkbVisitor, walk_wkb};

#[cfg(feature = "parquet")]
#[inline]
fn extend_envelope(env: &mut Option<[f64; 4]>, [x, y]: [f64; 2]) -> Result<(), WkbDecodeError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(WkbDecodeError::NonFinite(
            "non-finite coordinate in WKB geometry".into(),
        ));
    }
    *env = Some(match *env {
        Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
        None => [x, y, x, y],
    });
    Ok(())
}

#[cfg(feature = "parquet")]
struct CatalogWkbVisitor<'a> {
    env: Option<[f64; 4]>,
    polygons: Option<&'a mut Vec<Polygon>>,
    current_polygon: Option<Polygon>,
    spherical_edges: bool,
}

#[cfg(feature = "parquet")]
impl WkbVisitor for CatalogWkbVisitor<'_> {
    #[inline]
    fn on_point(&mut self, xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        if !(xy[0].is_nan() && xy[1].is_nan()) {
            extend_envelope(&mut self.env, xy)?;
        }
        Ok(())
    }

    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        // The vertex envelope need not enclose a great-circle arc.
        if self.spherical_edges && coords.len() > 1 {
            self.env = Some([-180.0, -90.0, 180.0, 90.0]);
        }
        for xy in coords {
            extend_envelope(&mut self.env, xy)?;
        }
        Ok(())
    }

    fn begin_polygon(&mut self, num_rings: usize) -> Result<(), WkbDecodeError> {
        if self.polygons.is_some() {
            self.current_polygon = Some(Polygon::with_capacity(num_rings));
        }
        Ok(())
    }

    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        if self.spherical_edges {
            return self.on_linestring(coords);
        }
        let mut ring = self
            .current_polygon
            .as_ref()
            .map(|_| Ring::with_capacity(coords.len()));
        for xy in coords {
            extend_envelope(&mut self.env, xy)?;
            if let Some(r) = ring.as_mut() {
                r.push(xy);
            }
        }
        if let (Some(poly), Some(r)) = (self.current_polygon.as_mut(), ring) {
            poly.push(r);
        }
        Ok(())
    }

    fn end_polygon(&mut self) -> Result<(), WkbDecodeError> {
        if let (Some(out), Some(poly)) = (self.polygons.as_mut(), self.current_polygon.take()) {
            out.push(poly);
        }
        Ok(())
    }
}

#[cfg(feature = "parquet")]
pub(crate) fn walk_catalog_wkb(
    wkb: &[u8],
    polygons: Option<&mut Vec<Polygon>>,
    spherical_edges: bool,
) -> Result<Option<[f64; 4]>, WkbDecodeError> {
    let mut visitor = CatalogWkbVisitor {
        env: None,
        polygons,
        current_polygon: None,
        spherical_edges,
    };
    let consumed = walk_wkb(
        wkb,
        parqour::wkb::WkbValidation::AllowTrailingBytes,
        &mut visitor,
    )?;
    if consumed != wkb.len() {
        return Err(WkbDecodeError::Malformed(format!(
            "trailing garbage in WKB geometry payload ({} unexpected byte(s))",
            wkb.len() - consumed
        )));
    }
    Ok(visitor.env)
}

/// Decode both the 2D `[xmin, ymin, xmax, ymax]` envelope and any polygons of an ISO WKB / EWKB
/// geometry in a single checked pass, returning a structured [`WkbDecodeError`].
#[cfg(feature = "parquet")]
pub fn decode_wkb_structured(wkb: &[u8]) -> Result<DecodedWkb, WkbDecodeError> {
    decode_wkb_with_edges(wkb, false)
}

#[cfg(feature = "parquet")]
pub(crate) fn decode_wkb_with_edges(
    wkb: &[u8],
    spherical: bool,
) -> Result<DecodedWkb, WkbDecodeError> {
    let mut polygons = Vec::new();
    let envelope = walk_catalog_wkb(wkb, (!spherical).then_some(&mut polygons), spherical)?;
    Ok(DecodedWkb { envelope, polygons })
}

/// Decode both the 2D `[xmin, ymin, xmax, ymax]` envelope and any polygons of an ISO WKB / EWKB
/// geometry in a single checked pass.
///
/// Rejects empty buffers, truncated payloads, non-finite coordinates, unsupported geometry types,
/// mismatched collection children, excessive nesting depth, and trailing bytes after the geometry.
#[cfg(feature = "parquet")]
pub fn decode_wkb_checked(wkb: &[u8]) -> Result<DecodedWkb, String> {
    decode_wkb_structured(wkb).map_err(|e| e.to_string())
}

/// The polygons of a WKB geometry (ISO or EWKB). Points and lines have none. `None` for
/// bytes this does not read: a curve, a surface, a truncated value, or trailing garbage.
#[cfg(feature = "parquet")]
pub fn polygons_from_wkb(wkb: &[u8]) -> Option<Vec<Polygon>> {
    decode_wkb_structured(wkb).ok().map(|d| d.polygons)
}

/// Decode the 2D `[xmin, ymin, xmax, ymax]` envelope of any ISO WKB / EWKB geometry:
/// `Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, `MultiPolygon`, and
/// `GeometryCollection` (including ISO Z/M/ZM and EWKB Z/M/SRID flags).
///
/// Returns:
/// - `Ok(Some([xmin, ymin, xmax, ymax]))` for a valid non-empty geometry with finite coordinates.
/// - `Ok(None)` for a valid empty geometry (e.g., `POINT EMPTY`, `LINESTRING EMPTY`, empty collection).
/// - `Err(reason)` for malformed, truncated, unsupported, or trailing-garbage WKB payloads.
#[cfg(feature = "parquet")]
pub fn wkb_envelope(wkb: &[u8]) -> Result<Option<[f64; 4]>, String> {
    parqour::wkb::wkb_summary(wkb)
        .map(|s| s.bounds.map(|b| [b.xmin, b.ymin, b.xmax, b.ymax]))
        .map_err(|e| e.to_string())
}

/// The samples of a request and which of them a footprint has covered so far.
#[derive(Debug)]
pub struct Coverage {
    cols: usize,
    words_per_row: usize,
    west: f64,
    /// Width of a column in degrees.
    dx: f64,
    /// Latitude of each row's samples, north to south.
    row_lat: Vec<f64>,
    /// Samples of the request no footprint holds yet.
    open: Vec<u64>,
    scratch: Vec<u64>,
    crossings: Vec<f64>,
    remaining: usize,
}

impl Coverage {
    /// `None` when the area holds no sample: it is empty, or thinner than the grid.
    pub fn new(area: &[Polygon], grid: SampleGrid) -> Option<Self> {
        let points = || area.iter().flatten().flatten();
        let fold = |f: fn(f64, f64) -> f64, pick: fn(&[f64; 2]) -> f64, start: f64| {
            points().map(pick).fold(start, f)
        };
        let west = fold(f64::min, |p| p[0], f64::INFINITY);
        let east = fold(f64::max, |p| p[0], f64::NEG_INFINITY);
        let south = fold(f64::min, |p| p[1], f64::INFINITY);
        let north = fold(f64::max, |p| p[1], f64::NEG_INFINITY);
        let (cols, rows) = (grid.cols as usize, grid.rows as usize);
        let sized = cols > 0
            && rows > 0
            && grid.cols <= SampleGrid::MAX_SIDE
            && grid.rows <= SampleGrid::MAX_SIDE;
        // An empty area leaves the bounds infinite, and the comparisons false.
        let bounded = east > west
            && north > south
            && [west, east, south, north].iter().all(|v| v.is_finite());
        if !(sized && bounded) {
            return None;
        }
        let mercator_y = |lat: f64| {
            (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0)
                .tan()
                .ln()
        };
        let (top, bottom) = (mercator_y(north), mercator_y(south));
        let row_lat: Vec<f64> = if grid.mercator_rows && top.is_finite() && bottom.is_finite() {
            (0..rows)
                .map(|r| {
                    let y = top - (r as f64 + 0.5) * (top - bottom) / rows as f64;
                    (2.0 * y.exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
                })
                .collect()
        } else {
            (0..rows)
                .map(|r| north - (r as f64 + 0.5) * (north - south) / rows as f64)
                .collect()
        };
        let words_per_row = cols.div_ceil(64);
        let mut this = Self {
            cols,
            words_per_row,
            west,
            dx: (east - west) / cols as f64,
            row_lat,
            open: vec![0; words_per_row * rows],
            scratch: vec![0; words_per_row * rows],
            crossings: Vec::new(),
            remaining: 0,
        };
        // The request's own samples: all of them for a box, else those inside its outline.
        if is_box(area, [west, south, east, north]) {
            for row in this.scratch.chunks_exact_mut(words_per_row) {
                set_bits(row, 0, cols);
            }
        } else {
            this.rasterize(area, false);
        }
        std::mem::swap(&mut this.open, &mut this.scratch);
        this.remaining = this.open.iter().map(|w| w.count_ones() as usize).sum();
        (this.remaining > 0).then_some(this)
    }

    /// Take a footprint. Returns how many samples it is the first to hold.
    pub fn add(&mut self, footprint: &[Polygon]) -> usize {
        let Some((first, last)) = self.rasterize(footprint, true) else {
            return 0;
        };
        let mut gained = 0;
        for i in first * self.words_per_row..(last + 1) * self.words_per_row {
            let fresh = self.scratch[i] & self.open[i];
            gained += fresh.count_ones() as usize;
            self.open[i] &= !fresh;
            self.scratch[i] = 0;
        }
        self.remaining -= gained;
        gained
    }

    /// Remaining uncovered samples in the grid.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Every sample of the request is held by some footprint.
    pub fn is_full(&self) -> bool {
        self.remaining == 0
    }

    fn rasterize(&mut self, polygons: &[Polygon], only_open: bool) -> Option<(usize, usize)> {
        let rows = self.row_lat.len();
        let mut touched: Option<(usize, usize)> = None;
        for polygon in polygons {
            let lats = || polygon.iter().flatten().map(|p| p[1]);
            let lons = || polygon.iter().flatten().map(|p| p[0]);
            let top = lats().fold(f64::NEG_INFINITY, f64::max);
            let bottom = lats().fold(f64::INFINITY, f64::min);
            let left = lons().fold(f64::INFINITY, f64::min);
            let right = lons().fold(f64::NEG_INFINITY, f64::max);
            if top.is_nan() || bottom.is_nan() || top < bottom || left.is_nan() || right.is_nan() {
                continue;
            }
            let first = self.row_lat.partition_point(|lat| *lat >= top);
            let end = self.row_lat.partition_point(|lat| *lat >= bottom);
            let column = |x: f64| {
                ((x - self.west) / self.dx - 0.5)
                    .ceil()
                    .clamp(0.0, self.cols as f64) as usize
            };
            let (from, to) = (column(left), column(right));
            if from >= to {
                continue;
            }
            let words = from / 64..(to - 1) / 64 + 1;
            for row in first..end.min(rows) {
                let base = row * self.words_per_row;
                if only_open
                    && self.open[base + words.start..base + words.end]
                        .iter()
                        .all(|w| *w == 0)
                {
                    continue;
                }
                let lat = self.row_lat[row];
                self.crossings.clear();
                for ring in polygon {
                    for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                        if (a[1] <= lat) != (b[1] <= lat) {
                            self.crossings
                                .push(a[0] + (lat - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
                        }
                    }
                }
                if self.crossings.len() < 2 {
                    continue;
                }
                self.crossings.sort_unstable_by(f64::total_cmp);
                let mut wrote = false;
                for pair in self.crossings.chunks_exact(2) {
                    let (from, to) = (column(pair[0]), column(pair[1]));
                    if from < to {
                        set_bits(&mut self.scratch[base..base + self.words_per_row], from, to);
                        wrote = true;
                    }
                }
                if wrote {
                    touched = Some(match touched {
                        Some((lo, hi)) => (lo.min(row), hi.max(row)),
                        None => (row, row),
                    });
                }
            }
        }
        touched
    }
}

/// Set bits `from..to` of a row.
fn set_bits(row: &mut [u64], from: usize, to: usize) {
    let (first, last) = (from / 64, (to - 1) / 64);
    let head = !0u64 << (from % 64);
    let tail = !0u64 >> (63 - (to - 1) % 64);
    if first == last {
        row[first] |= head & tail;
    } else {
        row[first] |= head;
        row[first + 1..last].fill(!0);
        row[last] |= tail;
    }
}

/// One ring that is the box itself: four corners, sides along the axes.
fn is_box(area: &[Polygon], [west, south, east, north]: [f64; 4]) -> bool {
    let [polygon] = area else { return false };
    let [ring] = polygon.as_slice() else {
        return false;
    };
    let closed = ring.len() == 5 && ring.first() == ring.last();
    let corners = if closed { &ring[..4] } else { ring.as_slice() };
    corners.len() == 4
        && corners
            .iter()
            .all(|p| (p[0] == west || p[0] == east) && (p[1] == south || p[1] == north))
        && (0..4).all(|i| (0..i).all(|j| corners[i] != corners[j]))
        && (0..4).all(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            (a[0] == b[0]) != (a[1] == b[1])
        })
}

#[cfg(test)]
mod tests;
