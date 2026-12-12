//! PROJ GeoTIFF (GTG) grids as pure in-memory data (#789): horizontal datum shift grids
//! ([`ShiftGrid`]) and geoid undulation grids ([`GeoidGrid`]).
//!
//! Loading and fetching live in `cogzilla-tiler`; this module only samples and applies grids.
//! Both kinds may carry subgrids (PROJ multi-grid files): a point is sampled from the finest
//! grid that covers it with valid samples, falling back to coarser (parent) grids.

use std::sync::Arc;

/// Row-major lon/lat lattice geometry shared by every grid kind.
///
/// `west`/`north` locate pixel `(0, 0)` as in the GeoTIFF tiepoint: its centre for
/// `PixelIsPoint`, its outer corner for `PixelIsArea`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    west: f64,
    north: f64,
    step_lon: f64,
    step_lat: f64,
    width: usize,
    height: usize,
    pixel_is_point: bool,
}

impl Lattice {
    /// A lattice of `width`×`height` nodes; `None` unless at least 2×2 with finite, positive
    /// steps. `west`/`north` place pixel `(0, 0)` as in the GeoTIFF tiepoint.
    pub fn new(west: f64, north: f64, step_lon: f64, step_lat: f64, width: usize, height: usize, pixel_is_point: bool) -> Option<Self> {
        let l = Self { west, north, step_lon, step_lat, width, height, pixel_is_point };
        l.valid().then_some(l)
    }

    /// The four row-major node indices and bilinear weights at a point (with ±360° longitude
    /// wrapping), or `None` outside the lattice.
    #[inline]
    pub fn nodes(&self, lon: f64, lat: f64) -> Option<([usize; 4], [f64; 4])> {
        self.locate(lon, lat)
    }

    /// Cell area in square degrees.
    #[inline]
    pub fn cell_area(&self) -> f64 {
        self.cell()
    }

    fn valid(&self) -> bool {
        self.width >= 2
            && self.height >= 2
            && self.west.is_finite()
            && self.north.is_finite()
            && self.step_lon.is_finite()
            && self.step_lat.is_finite()
            && self.step_lon > 0.0
            && self.step_lat > 0.0
    }

    /// Whether the columns tile the full 360° without a duplicated closing column, so the last
    /// column interpolates back to the first.
    #[inline]
    fn periodic(&self) -> bool {
        (self.width as f64 * self.step_lon - 360.0).abs() < 1e-6
    }

    #[inline]
    fn half(&self) -> f64 {
        if self.pixel_is_point { 0.0 } else { 0.5 }
    }

    /// Latitude of node row `r`.
    #[inline]
    fn node_lat(&self, r: usize) -> f64 {
        self.north - (r as f64 + self.half()) * self.step_lat
    }

    /// Fractional column of `lon`, wrapping by ±360° into the grid's longitude span
    /// (`0..width` for periodic grids, else nominally `0..=width - 1`), so `0..360` grids
    /// answer `-180..180` queries and vice versa.
    fn col(&self, lon: f64) -> f64 {
        let at = |lon: f64| (lon - self.west) / self.step_lon - self.half();
        let c = at(lon);
        if self.periodic() {
            let w = self.width as f64;
            let r = c.rem_euclid(w);
            return if r >= w { 0.0 } else { r };
        }
        let last = (self.width - 1) as f64;
        if c < 0.0 {
            let w = at(lon + 360.0);
            if w <= last {
                return w;
            }
        } else if c > last {
            let w = at(lon - 360.0);
            if w >= 0.0 {
                return w;
            }
        }
        c
    }

    /// The four bilinear node indices and weights at a point, or `None` outside the lattice.
    fn locate(&self, lon: f64, lat: f64) -> Option<([usize; 4], [f64; 4])> {
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let col = self.col(lon);
        let row = (self.north - lat) / self.step_lat - self.half();
        const EPS: f64 = 1e-9;
        let periodic = self.periodic();
        let last_c = if periodic { self.width as f64 } else { (self.width - 1) as f64 };
        let last_r = (self.height - 1) as f64;
        if !(-EPS..=last_c + EPS).contains(&col) || !(-EPS..=last_r + EPS).contains(&row) {
            return None;
        }
        let (col, row) = (col.clamp(0.0, last_c), row.clamp(0.0, last_r));
        let (c0, c1) = if periodic {
            let c0 = (col.floor() as usize).min(self.width - 1);
            (c0, (c0 + 1) % self.width)
        } else {
            let c0 = (col.floor() as usize).min(self.width - 2);
            (c0, c0 + 1)
        };
        let r0 = (row.floor() as usize).min(self.height - 2);
        let (fx, fy) = (col - c0 as f64, row - r0 as f64);
        let (top, bot) = (r0 * self.width, (r0 + 1) * self.width);
        Some((
            [top + c0, top + c1, bot + c0, bot + c1],
            [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy],
        ))
    }

    /// Clamp a point into the sampling domain (longitude only for non-periodic grids).
    fn clamp(&self, lon: f64, lat: f64) -> (f64, f64) {
        let col = self.col(lon);
        let lon = if self.periodic() {
            lon
        } else {
            let c = col.clamp(0.0, (self.width - 1) as f64);
            lon + (c - col) * self.step_lon
        };
        let top = self.node_lat(0);
        let bottom = self.node_lat(self.height - 1);
        (lon, lat.clamp(bottom, top))
    }

    /// Cell area, used to order grids finest first.
    #[inline]
    fn cell(&self) -> f64 {
        self.step_lon * self.step_lat
    }
}

/// FNV-1a hasher for stable grid identities.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn mix(&mut self, bits: u64) {
        for b in bits.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn lattice(&mut self, l: &Lattice) {
        for v in [l.west, l.north, l.step_lon, l.step_lat] {
            self.mix(v.to_bits());
        }
        self.mix(l.width as u64);
        self.mix(l.height as u64);
        self.mix(u64::from(l.pixel_is_point));
    }
}

/// One lattice with `K` sample planes, plus finer subgrids sorted finest first.
#[derive(Clone)]
struct Grid<const K: usize> {
    lat: Lattice,
    planes: [Vec<f64>; K],
    /// Flattened descendants, finest first; each entry has no subgrids of its own.
    subgrids: Arc<[Grid<K>]>,
    id: u64,
}

impl<const K: usize> Grid<K> {
    fn new(lat: Lattice, planes: [Vec<f64>; K]) -> Option<Self> {
        let n = lat.width.checked_mul(lat.height)?;
        if !lat.valid() || planes.iter().any(|p| p.len() != n) {
            return None;
        }
        let mut h = Fnv::new();
        h.lattice(&lat);
        planes.iter().flatten().for_each(|v| h.mix(v.to_bits()));
        Some(Self { lat, planes, subgrids: Arc::from([]), id: h.0 })
    }

    fn with_subgrids(mut self, subs: impl IntoIterator<Item = Self>) -> Self {
        let mut flat: Vec<Self> = self.subgrids.iter().cloned().collect();
        for mut s in subs {
            flat.extend(s.subgrids.iter().cloned());
            s.subgrids = Arc::from([]);
            flat.push(s);
        }
        flat.sort_by(|a, b| a.lat.cell().total_cmp(&b.lat.cell()));
        let mut h = Fnv(self.id);
        flat.iter().for_each(|s| h.mix(s.id));
        self.id = h.0;
        self.subgrids = flat.into();
        self
    }

    /// Bilinear samples from this lattice alone, `None` outside it or next to a non-finite node.
    fn sample_own(&self, lon: f64, lat: f64) -> Option<[f64; K]> {
        let (idx, w) = self.lat.locate(lon, lat)?;
        let mut out = [0.0; K];
        for (o, plane) in out.iter_mut().zip(&self.planes) {
            for (k, wk) in idx.iter().zip(w) {
                let s = plane[*k];
                if !s.is_finite() {
                    return None;
                }
                *o += wk * s;
            }
        }
        Some(out)
    }

    /// Samples from the finest covering grid with valid nodes, and that grid's lattice.
    fn sample(&self, lon: f64, lat: f64) -> Option<([f64; K], &Lattice)> {
        self.subgrids
            .iter()
            .find_map(|g| g.sample_own(lon, lat).map(|v| (v, &g.lat)))
            .or_else(|| self.sample_own(lon, lat).map(|v| (v, &self.lat)))
    }
}

/// A lon/lat grid of horizontal offsets (in degrees) from a source datum to WGS84, with
/// optional finer subgrids.
///
/// Offsets are stored east- and north-positive in degrees, whatever the file's units and
/// sign convention were.
#[derive(Clone)]
pub struct ShiftGrid(Grid<2>);

impl std::fmt::Debug for ShiftGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let l = &self.0.lat;
        f.debug_struct("ShiftGrid")
            .field("west_deg", &l.west)
            .field("north_deg", &l.north)
            .field("step_deg", &(l.step_lon, l.step_lat))
            .field("size", &(l.width, l.height))
            .field("pixel_is_point", &l.pixel_is_point)
            .field("subgrids", &self.0.subgrids.len())
            .field("id", &format_args!("{:016x}", self.0.id))
            .finish()
    }
}

impl PartialEq for ShiftGrid {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id && self.0.lat == other.0.lat
    }
}

impl ShiftGrid {
    const MAX_INVERSE_ITERS: usize = 10;
    /// Fixed-point step tolerance: 1e-12 rad would be 5.7e-11°; this is tighter.
    const INVERSE_TOL_DEG: f64 = 1e-12;
    const INVERSE_CHECK_DEG: f64 = 1e-10;

    /// Build a grid from row-major (north to south) east/north offsets in degrees. Returns
    /// `None` unless the grid is at least 2×2, steps are finite and positive, and both offset
    /// arrays hold `width * height` values.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        west_deg: f64,
        north_deg: f64,
        step_lon_deg: f64,
        step_lat_deg: f64,
        width: usize,
        height: usize,
        pixel_is_point: bool,
        dlon_deg: Vec<f64>,
        dlat_deg: Vec<f64>,
    ) -> Option<Self> {
        let lat = Lattice {
            west: west_deg,
            north: north_deg,
            step_lon: step_lon_deg,
            step_lat: step_lat_deg,
            width,
            height,
            pixel_is_point,
        };
        Grid::new(lat, [dlon_deg, dlat_deg]).map(Self)
    }

    /// Like [`Self::new`] with offsets in metres east/north, converted per node row to degrees
    /// on the GRS80 ellipsoid (PROJ's `easting_offset` / `northing_offset` bands).
    #[allow(clippy::too_many_arguments)]
    pub fn from_metres(
        west_deg: f64,
        north_deg: f64,
        step_lon_deg: f64,
        step_lat_deg: f64,
        width: usize,
        height: usize,
        pixel_is_point: bool,
        mut east_m: Vec<f64>,
        mut north_m: Vec<f64>,
    ) -> Option<Self> {
        let n = width.checked_mul(height)?;
        if east_m.len() != n || north_m.len() != n {
            return None;
        }
        let half = if pixel_is_point { 0.0 } else { 0.5 };
        for r in 0..height {
            let lat = north_deg - (r as f64 + half) * step_lat_deg;
            for i in r * width..(r + 1) * width {
                let (dlon, dlat) = metres_to_degrees(lat, east_m[i], north_m[i]);
                (east_m[i], north_m[i]) = (dlon, dlat);
            }
        }
        Self::new(west_deg, north_deg, step_lon_deg, step_lat_deg, width, height, pixel_is_point, east_m, north_m)
    }

    /// Attach finer subgrids (and their own subgrids). Sampling prefers the finest grid that
    /// covers a point with valid nodes, falling back to this grid.
    #[must_use]
    pub fn with_subgrids(self, subgrids: impl IntoIterator<Item = Self>) -> Self {
        Self(self.0.with_subgrids(subgrids.into_iter().map(|s| s.0)))
    }

    /// Number of attached subgrids (all levels).
    #[inline]
    pub fn subgrid_count(&self) -> usize {
        self.0.subgrids.len()
    }

    /// Stable content hash identifying this grid and its subgrids.
    #[inline]
    pub fn id(&self) -> u64 {
        self.0.id
    }

    #[inline]
    pub fn west_deg(&self) -> f64 {
        self.0.lat.west
    }

    #[inline]
    pub fn north_deg(&self) -> f64 {
        self.0.lat.north
    }

    #[inline]
    pub fn step_lon_deg(&self) -> f64 {
        self.0.lat.step_lon
    }

    #[inline]
    pub fn step_lat_deg(&self) -> f64 {
        self.0.lat.step_lat
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.0.lat.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.0.lat.height
    }

    #[inline]
    pub fn pixel_is_point(&self) -> bool {
        self.0.lat.pixel_is_point
    }

    /// Bilinear `(dlon_deg, dlat_deg)` at a source-datum point from the finest covering grid,
    /// or `None` outside every grid or next to non-finite samples.
    pub fn sample(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        self.0.sample(lon_deg, lat_deg).map(|([dlon, dlat], _)| (dlon, dlat))
    }

    /// Source datum → target (WGS84) degrees.
    #[inline]
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        let (dlon, dlat) = self.sample(lon_deg, lat_deg)?;
        Some((lon_deg + dlon, lat_deg + dlat))
    }

    /// Target (WGS84) → source datum degrees by fixed-point iteration on [`Self::forward`]
    /// (typically 3–4 iterations to below 1e-12 rad).
    ///
    /// Iterates are kept inside the grid that answered the previous step, so targets just
    /// past an edge still resolve. Returns `None` unless the iteration converges to a source
    /// point whose forward shift reproduces the target.
    pub fn inverse(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let first = self.0.sample(lon_deg, lat_deg).map_or(&self.0.lat, |(_, l)| l);
        let (mut lon, mut lat) = first.clamp(lon_deg, lat_deg);
        for _ in 0..Self::MAX_INVERSE_ITERS {
            let ([dlon, dlat], lattice) = self.0.sample(lon, lat)?;
            // A candidate some grid covers is kept as is, so iterates can cross from a child
            // into its parent; only uncovered candidates are pulled back into the last grid.
            let (clon, clat) = (lon_deg - dlon, lat_deg - dlat);
            let (nlon, nlat) =
                if self.0.sample(clon, clat).is_some() { (clon, clat) } else { lattice.clamp(clon, clat) };
            let done = (nlon - lon).abs() <= Self::INVERSE_TOL_DEG
                && (nlat - lat).abs() <= Self::INVERSE_TOL_DEG;
            (lon, lat) = (nlon, nlat);
            if done {
                let (fl, ft) = self.forward(lon, lat)?;
                let ok = (fl - lon_deg).abs() <= Self::INVERSE_CHECK_DEG
                    && (ft - lat_deg).abs() <= Self::INVERSE_CHECK_DEG;
                return ok.then_some((lon, lat));
            }
        }
        None
    }
}

/// A lon/lat grid of geoid undulations `N` in metres (height of the geoid above the WGS84
/// ellipsoid), with optional finer subgrids: `h_ellipsoidal = H_orthometric + N`.
#[derive(Clone)]
pub struct GeoidGrid(Grid<1>);

impl std::fmt::Debug for GeoidGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let l = &self.0.lat;
        f.debug_struct("GeoidGrid")
            .field("west_deg", &l.west)
            .field("north_deg", &l.north)
            .field("step_deg", &(l.step_lon, l.step_lat))
            .field("size", &(l.width, l.height))
            .field("subgrids", &self.0.subgrids.len())
            .field("id", &format_args!("{:016x}", self.0.id))
            .finish()
    }
}

impl PartialEq for GeoidGrid {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id && self.0.lat == other.0.lat
    }
}

impl GeoidGrid {
    /// Build a grid from row-major (north to south) undulations in metres; same geometry
    /// rules as [`ShiftGrid::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        west_deg: f64,
        north_deg: f64,
        step_lon_deg: f64,
        step_lat_deg: f64,
        width: usize,
        height: usize,
        pixel_is_point: bool,
        undulation_m: Vec<f64>,
    ) -> Option<Self> {
        let lat = Lattice {
            west: west_deg,
            north: north_deg,
            step_lon: step_lon_deg,
            step_lat: step_lat_deg,
            width,
            height,
            pixel_is_point,
        };
        Grid::new(lat, [undulation_m]).map(Self)
    }

    /// Attach finer subgrids; see [`ShiftGrid::with_subgrids`].
    #[must_use]
    pub fn with_subgrids(self, subgrids: impl IntoIterator<Item = Self>) -> Self {
        Self(self.0.with_subgrids(subgrids.into_iter().map(|s| s.0)))
    }

    /// Stable content hash identifying this grid and its subgrids.
    #[inline]
    pub fn id(&self) -> u64 {
        self.0.id
    }

    /// Bilinear undulation `N` (metres) at a point, from the finest covering grid.
    pub fn undulation(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        self.0.sample(lon_deg, lat_deg).map(|([n], _)| n)
    }
}

/// GRS80 semi-major axis (m) and first eccentricity squared; WGS84 differs below 0.1 mm here.
const GRS80_A: f64 = 6_378_137.0;
const GRS80_E2: f64 = 0.006_694_380_022_900_787;

/// Convert an east/north offset in metres at latitude `lat_deg` to `(dlon_deg, dlat_deg)`
/// through the meridional and prime-vertical radii of curvature of GRS80.
pub fn metres_to_degrees(lat_deg: f64, east_m: f64, north_m: f64) -> (f64, f64) {
    let phi = lat_deg.to_radians();
    let w2 = 1.0 - GRS80_E2 * phi.sin().powi(2);
    let n = GRS80_A / w2.sqrt();
    let m = GRS80_A * (1.0 - GRS80_E2) / (w2 * w2.sqrt());
    ((east_m / (n * phi.cos())).to_degrees(), (north_m / m).to_degrees())
}

/// Vertical reference for DEM heights (`?vertical_datum=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VerticalDatum {
    /// Heights above the WGS84 ellipsoid (no geoid applied).
    Ellipsoid,
    /// EGM96 orthometric heights.
    Egm96,
    /// EGM2008 orthometric heights.
    Egm2008,
    /// NAVD88 heights through the NOAA GEOID18 hybrid geoid.
    Geoid18,
}

impl VerticalDatum {
    /// Accepted `?vertical_datum=` values.
    pub const NAMES: [&'static str; 4] = ["egm2008", "egm96", "geoid18", "ellipsoid"];

    /// Parse a `?vertical_datum=` value (ASCII case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ellipsoid" | "wgs84" => Some(Self::Ellipsoid),
            "egm96" => Some(Self::Egm96),
            "egm2008" | "egm08" => Some(Self::Egm2008),
            "geoid18" | "navd88" => Some(Self::Geoid18),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ellipsoid => "ellipsoid",
            Self::Egm96 => "egm96",
            Self::Egm2008 => "egm2008",
            Self::Geoid18 => "geoid18",
        }
    }

    /// The vertical datum of a GeoTIFF `VerticalCSTypeGeoKey` (EPSG vertical CRS) code:
    /// EGM96 (5773), EGM2008 (3855), NAVD88 (5703). Other codes are not recognised.
    pub fn from_vertical_epsg(code: u16) -> Option<Self> {
        match code {
            5773 => Some(Self::Egm96),
            3855 => Some(Self::Egm2008),
            5703 => Some(Self::Geoid18),
            _ => None,
        }
    }

    /// The `cdn.proj.org` geoid model file, `None` for the ellipsoid.
    pub const fn grid_name(self) -> Option<&'static str> {
        match self {
            Self::Ellipsoid => None,
            Self::Egm96 => Some("us_nga_egm96_15.tif"),
            Self::Egm2008 => Some("us_nga_egm08_25.tif"),
            Self::Geoid18 => Some("us_noaa_g2018u0.tif"),
        }
    }
}

impl std::fmt::Display for VerticalDatum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests;
