//! PROJ GeoTIFF (GTG) grids (#789): parsing multi-grid files, decoding the blocks a lon/lat
//! window touches, and attaching horizontal shift grids to dataset CRS models.
//!
//! Grids come from `COGZILLA_PROJ_DATA` / `COGZILLA_DATUM_GRIDS` files, or — only when
//! `COGZILLA_PROJ_NETWORK=true` — from range reads of `cdn.proj.org` through a dedicated
//! `cogzilla_io::ProjGridStore`. With the network off nothing here issues a request.

use crate::TilerError;
use cogzilla_proj::grids::{DatumCode, GeoidGrid, GridLattice, ShiftGrid};
use cogzilla_proj::{CrsError, CrsModel, DatumBridge, GeoKeys, GridFallback};
use cogzilla_tiff::{GridIfd, IfdMeta, PlanarConfig, SampleType};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

mod points;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod remote;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::{PROJ_CDN_BASE, ProjGridStore};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use points::GeoidPlan;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use remote::RemoteGtg;

fn bad(msg: impl std::fmt::Display) -> TilerError {
    TilerError::BadRequest(format!("GTG grid: {msg}"))
}

/// Lon/lat window `[west, south, east, north]` in degrees.
pub type LonLatBox = [f64; 4];

/// The grid IFDs of one GTG file.
#[derive(Debug, Clone)]
pub struct GtgHeader {
    grids: Vec<GridIfd>,
}

/// Byte offset and length of one block of one grid.
pub type BlockRef = (u64, u64);

/// Where encoded blocks come from: a whole file in memory, or fetched blocks keyed by offset.
#[derive(Debug)]
pub enum Blocks<'a> {
    Whole(&'a [u8]),
    Fetched(&'a HashMap<u64, bytes::Bytes>),
}

impl Blocks<'_> {
    pub fn get(&self, off: u64, len: u64) -> Option<&[u8]> {
        match self {
            Self::Whole(b) => {
                b.get(usize::try_from(off).ok()?..usize::try_from(off.checked_add(len)?).ok()?)
            }
            Self::Fetched(m) => m
                .get(&off)
                .map(|b| &b[..])
                .filter(|b| b.len() as u64 >= len),
        }
    }
}

/// How the bands of a grid map to offsets.
#[derive(Clone, Copy, Debug)]
enum Bands {
    /// Angular offsets: band indices and factors to east/north-positive degrees.
    Angular {
        lat: usize,
        lon: usize,
        lat_k: f64,
        lon_k: f64,
    },
    /// `easting_offset` / `northing_offset` in metres.
    Metres { east: usize, north: usize },
    /// `geoid_undulation` in metres.
    Geoid { band: usize },
}

/// A pixel window `[x0, x1) × [y0, y1)` of one grid `w` columns wide; when `x1 <= x0` it wraps
/// around a 0..360 grid's seam (columns `x0..w` then `0..x1`).
#[derive(Clone, Copy, Debug)]
struct Window {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    w: usize,
}

impl Window {
    fn wraps(&self) -> bool {
        self.x1 <= self.x0
    }

    fn cols(&self) -> usize {
        if self.wraps() {
            self.w - self.x0 + self.x1
        } else {
            self.x1 - self.x0
        }
    }

    /// Window column of grid column `gx`.
    fn col_of(&self, gx: usize) -> Option<usize> {
        if gx >= self.x0 && (self.wraps() || gx < self.x1) {
            Some(gx - self.x0)
        } else if self.wraps() && gx < self.x1 {
            Some(self.w - self.x0 + gx)
        } else {
            None
        }
    }

    /// Whether the block at `(bx, by)` of size `tw`×`th` overlaps the window.
    fn touches(&self, bx: usize, by: usize, tw: usize, th: usize) -> bool {
        let rows = by < self.y1 && by + th > self.y0;
        let cols = if self.wraps() {
            bx + tw > self.x0 || bx < self.x1
        } else {
            bx < self.x1 && bx + tw > self.x0
        };
        rows && cols
    }
}

impl GtgHeader {
    /// Parse the grid IFDs (top-level chain and `SubIFDs`) from a file prefix. A too-short
    /// prefix yields [`cogzilla_tiff::TiffError::NeedMoreBytes`] through `Err(Ok(required))`.
    pub fn parse(prefix: &[u8]) -> Result<Self, Result<u64, TilerError>> {
        match cogzilla_tiff::parse_grid_ifds(prefix) {
            Ok(grids) => Ok(Self { grids }),
            Err(cogzilla_tiff::TiffError::NeedMoreBytes { required, .. }) => Err(Ok(required)),
            Err(e) => Err(Err(bad(e))),
        }
    }

    /// Parse a whole in-memory file.
    pub fn parse_whole(bytes: &[u8]) -> Result<Self, TilerError> {
        Self::parse(bytes).map_err(|e| match e {
            Ok(_) => bad("truncated file"),
            Err(e) => e,
        })
    }

    fn base(&self) -> &GridIfd {
        &self.grids[0]
    }

    /// Band metadata value of grid `g`, inheriting from the first grid when `g` has none.
    fn meta<'a>(&'a self, g: &'a GridIfd, b: usize, key: &str) -> Option<&'a str> {
        let find = |gi: &'a GridIfd| {
            gi.index
                .band_metadata
                .get(b)?
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v.trim())
        };
        find(g).or_else(|| find(self.base()))
    }

    fn band(&self, g: &GridIfd, name: &str) -> Option<usize> {
        let find = |gi: &GridIfd| {
            gi.index
                .band_descriptions
                .iter()
                .position(|d| d.trim().eq_ignore_ascii_case(name))
        };
        let own_named = g
            .index
            .band_descriptions
            .iter()
            .any(|d| !d.trim().is_empty());
        if own_named {
            find(g)
        } else {
            find(g).or_else(|| find(self.base()))
        }
    }

    /// Band layout of grid `g`, checked against its own `SamplesPerPixel` (inherited band
    /// positions may not exist in a smaller child grid).
    fn bands(&self, g: &GridIfd, want_geoid: bool) -> Result<Bands, TilerError> {
        let bands = self.bands_unchecked(g, want_geoid)?;
        let n = usize::from(g.index.ifds[0].samples_per_pixel);
        let used: Vec<usize> = match bands {
            Bands::Angular { lat, lon, .. } => vec![lat, lon],
            Bands::Metres { east, north } => vec![east, north],
            Bands::Geoid { band } => vec![band],
        };
        if used.iter().any(|&b| b >= n) {
            return Err(bad(format!(
                "a grid has {n} band(s) but its offsets are described on band {}",
                used.iter().max().map_or(0, |b| b + 1)
            )));
        }
        Ok(bands)
    }

    fn bands_unchecked(&self, g: &GridIfd, want_geoid: bool) -> Result<Bands, TilerError> {
        if want_geoid {
            return match self.band(g, "geoid_undulation") {
                Some(band) => {
                    match self
                        .meta(g, band, "UNITTYPE")
                        .or_else(|| self.meta(g, band, "UNIT"))
                        .map(str::to_ascii_lowercase)
                        .as_deref()
                    {
                        None | Some("metre" | "metres" | "meter" | "meters" | "m") => {
                            Ok(Bands::Geoid { band })
                        }
                        Some(other) => Err(bad(format!("unsupported undulation unit '{other}'"))),
                    }
                }
                None => Err(bad("no geoid_undulation band (not a vertical geoid grid)")),
            };
        }
        if let (Some(east), Some(north)) = (
            self.band(g, "easting_offset"),
            self.band(g, "northing_offset"),
        ) {
            for b in [east, north] {
                match self
                    .meta(g, b, "UNITTYPE")
                    .or_else(|| self.meta(g, b, "UNIT"))
                    .map(str::to_ascii_lowercase)
                    .as_deref()
                {
                    None | Some("metre" | "metres" | "meter" | "meters" | "m") => {}
                    Some(other) => return Err(bad(format!("unsupported offset unit '{other}'"))),
                }
            }
            return Ok(Bands::Metres { east, north });
        }
        let (Some(lat), Some(lon)) = (
            self.band(g, "latitude_offset"),
            self.band(g, "longitude_offset"),
        ) else {
            return Err(bad(
                "no latitude_offset/longitude_offset or easting_offset/northing_offset bands (only horizontal offset grids are supported)",
            ));
        };
        let to_deg = |b: usize| -> Result<f64, TilerError> {
            match self
                .meta(g, b, "UNITTYPE")
                .or_else(|| self.meta(g, b, "UNIT"))
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                None | Some("arc-second" | "arc-seconds" | "arcsec") => Ok(1.0 / 3600.0),
                Some("degree" | "degrees") => Ok(1.0),
                Some("radian" | "radians") => Ok(1f64.to_degrees()),
                Some(other) => Err(bad(format!("unsupported offset unit '{other}'"))),
            }
        };
        let west = self
            .meta(g, lon, "positive_value")
            .is_some_and(|v| v.eq_ignore_ascii_case("west"));
        Ok(Bands::Angular {
            lat,
            lon,
            lat_k: to_deg(lat)?,
            lon_k: if west { -1.0 } else { 1.0 } * to_deg(lon)?,
        })
    }

    fn check_geometry(g: &GridIfd) -> Result<(), TilerError> {
        let ifd = &g.index.ifds[0];
        let t = ifd.pixel_to_crs;
        if g.index.georef != cogzilla_tiff::Georef::Affine
            || t.b != 0.0
            || t.d != 0.0
            || t.a <= 0.0
            || t.e >= 0.0
        {
            return Err(bad(
                "needs a north-up ModelPixelScale/ModelTiepoint georeference",
            ));
        }
        if g.index.geo_keys.model_type == Some(1) {
            return Err(bad("grid must be in a geographic CRS"));
        }
        if !matches!(ifd.sample_type, SampleType::Float32 | SampleType::Float64) {
            return Err(bad("offset bands must be Float32 or Float64"));
        }
        Ok(())
    }

    /// Pixel window of grid `g` covering `bbox` (plus one node of margin), aligned to whole
    /// blocks; the full grid when `bbox` is `None`. `None` when they do not intersect.
    fn window(g: &GridIfd, bbox: Option<LonLatBox>) -> Option<Window> {
        let ifd = &g.index.ifds[0];
        let (w, h) = (ifd.width as usize, ifd.height as usize);
        let Some([bw, bs, be, bn]) = bbox else {
            return Some(Window {
                x0: 0,
                x1: w,
                y0: 0,
                y1: h,
                w,
            });
        };
        let t = ifd.pixel_to_crs;
        let rows = ((t.f - bn) / -t.e).floor() - 1.0..=((t.f - bs) / -t.e).ceil() + 1.0;
        let (y0, y1) = (rows.start().max(0.0), rows.end().min(h as f64));
        if y0 >= y1 {
            return None;
        }
        // Longitude may be expressed in the other ±360 convention than the grid.
        let mut ranges: Vec<(f64, f64)> = Vec::new();
        for shift in [-360.0, 0.0, 360.0] {
            let c0 = ((bw + shift - t.c) / t.a).floor() - 1.0;
            let c1 = ((be + shift - t.c) / t.a).ceil() + 1.0;
            let (c0, c1) = (c0.max(0.0), c1.min(w as f64));
            if c0 < c1 {
                ranges.push((c0, c1));
            }
        }
        if ranges.is_empty() {
            return None;
        }
        let (tw, th) = (
            ifd.tile_width.max(1) as usize,
            ifd.tile_height.max(1) as usize,
        );
        let align = |lo: f64, hi: f64, t: usize, n: usize| {
            let lo = (lo as usize / t) * t;
            let hi = ((hi as usize).div_ceil(t) * t).min(n);
            // Keep at least 2 nodes per axis.
            if hi - lo < 2 {
                let lo = lo.min(n.saturating_sub(2));
                (lo, (lo + 2).min(n))
            } else {
                (lo, hi)
            }
        };
        let (y0, y1) = align(y0, y1, th, h);
        // A window across the seam of a 0..360 grid wraps from its last columns to its first.
        let periodic = (w as f64 * t.a - 360.0).abs() < 1e-6;
        let low = ranges.iter().find(|r| r.0 == 0.0).copied();
        let high = ranges
            .iter()
            .find(|r| r.1 == w as f64 && r.0 > 0.0)
            .copied();
        if periodic
            && let (Some(low), Some(high)) = (low, high)
            && low.1 < high.0
        {
            let (_, x1) = align(0.0, low.1, tw, w);
            let (x0, _) = align(high.0, w as f64, tw, w);
            if x1 < x0 {
                return Some(Window { x0, x1, y0, y1, w });
            }
        }
        let lo = ranges.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
        let hi = ranges.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
        let (x0, x1) = align(lo, hi, tw, w);
        Some(Window { x0, x1, y0, y1, w })
    }

    /// Blocks of every grid that `bbox` touches (all blocks when `None`).
    pub fn blocks_for(&self, bbox: Option<LonLatBox>) -> Vec<BlockRef> {
        let mut out = Vec::new();
        for g in &self.grids {
            if let Some(win) = Self::window(g, bbox) {
                for_each_block(&g.index.ifds[0], win, |_, off, len| out.push((off, len)));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Target CRS EPSG codes accepted as WGS84 for this WGS84-target shift model.
    const WGS84_TARGETS: [u32; 5] = [4326, 4979, 4269, 4258, 7844];

    /// Reject grids whose dataset-level `target_crs_epsg_code` / `target_crs_wkt` is not WGS84
    /// (or a WGS84-equivalent realisation); an absent target is accepted.
    fn check_target_crs(&self) -> Result<(), TilerError> {
        let Some(xml) = self.base().gdal_metadata.as_deref() else {
            return Ok(());
        };
        if let Some(code) = dataset_item(xml, "target_crs_epsg_code") {
            return match code.trim().parse::<u32>() {
                Ok(c) if Self::WGS84_TARGETS.contains(&c) => Ok(()),
                _ => Err(bad(format!(
                    "unsupported target_crs_epsg_code '{}' (only WGS84 targets)",
                    code.trim()
                ))),
            };
        }
        if let Some(wkt) = dataset_item(xml, "target_crs_wkt") {
            let upper = wkt.to_ascii_uppercase();
            let wgs84 = ["WGS 84", "WGS84", "WORLD GEODETIC SYSTEM 1984"]
                .iter()
                .any(|n| upper.contains(n))
                || [
                    "\"EPSG\",4326]",
                    "\"EPSG\",4979]",
                    "ID[\"EPSG\",4326",
                    "ID[\"EPSG\",4979",
                ]
                .iter()
                .any(|n| upper.replace(' ', "").contains(n));
            if !wgs84 {
                return Err(bad("unsupported target_crs_wkt (only WGS84 targets)"));
            }
        }
        Ok(())
    }

    /// Decode every grid intersecting `bbox` and nest them: the coarsest grid becomes the
    /// root and the rest its subgrids. Planes come out scaled and nodata-masked.
    fn assemble<G>(
        &self,
        bbox: Option<LonLatBox>,
        blocks: &Blocks<'_>,
        want_geoid: bool,
        build: impl Fn(&GridIfd, Window, Bands, Vec<Vec<f64>>) -> Option<G>,
        cell: impl Fn(&G) -> f64,
        nest: impl FnOnce(G, Vec<G>) -> Result<G, TilerError>,
    ) -> Result<Option<G>, TilerError> {
        if !want_geoid {
            self.check_target_crs()?;
        }
        let mut built = Vec::new();
        for g in &self.grids {
            Self::check_geometry(g)?;
            let Some(win) = Self::window(g, bbox) else {
                continue;
            };
            let bands = self.bands(g, want_geoid)?;
            let planes = decode_window(blocks, g, win)?;
            let nodata = g
                .index
                .nodata_f64
                .or(g.index.nodata.map(f64::from))
                .filter(|v| v.is_finite());
            let f32_samples = g.index.ifds[0].sample_type == SampleType::Float32;
            let scaled = |b: usize, plane: &[f64]| -> Vec<f64> {
                let s = g.index.scales_f64.get(b).copied().unwrap_or(1.0);
                let o = g.index.offsets_f64.get(b).copied().unwrap_or(0.0);
                plane
                    .iter()
                    .map(|&v| {
                        let hole = nodata.is_some_and(|nd| {
                            v == nd || (f32_samples && (v as f32) == (nd as f32))
                        });
                        if hole { f64::NAN } else { v * s + o }
                    })
                    .collect()
            };
            let planes = planes
                .iter()
                .enumerate()
                .map(|(b, p)| scaled(b, p))
                .collect();
            let grid = build(g, win, bands, planes)
                .ok_or_else(|| bad("grid must be at least 2×2 with finite geometry"))?;
            built.push(grid);
        }
        if built.is_empty() {
            return Ok(None);
        }
        let root = built
            .iter()
            .enumerate()
            .max_by(|a, b| cell(a.1).total_cmp(&cell(b.1)))
            .map_or(0, |(i, _)| i);
        let root_grid = built.swap_remove(root);
        Ok(Some(nest(root_grid, built)?))
    }

    /// The geodetic datum the grid shifts from, from the file's `source_crs_epsg_code`
    /// metadata or its `GeographicTypeGeoKey` (PROJ GTG convention).
    pub fn source_datum(&self) -> Option<DatumCode> {
        let base = self.base();
        let from_metadata = base
            .gdal_metadata
            .as_deref()
            .and_then(|xml| dataset_item(xml, "source_crs_epsg_code"))
            .and_then(|code| code.trim().parse::<u32>().ok());
        from_metadata
            .or_else(|| base.index.geo_keys.geographic_type.map(u32::from))
            .and_then(DatumCode::of_crs_epsg)
    }

    /// Geometry `(west, north, step_lon, step_lat, width, height, pixel_is_point)` of a window.
    fn geometry(g: &GridIfd, win: Window) -> (f64, f64, f64, f64, usize, usize, bool) {
        let t = g.index.ifds[0].pixel_to_crs;
        // The parsed affine addresses pixel corners; PixelIsPoint tiepoints are centres.
        let pixel_is_point = g.index.geo_keys.raster_type == Some(2);
        let half = if pixel_is_point { 0.5 } else { 0.0 };
        (
            t.c + (win.x0 as f64 + half) * t.a,
            t.f + (win.y0 as f64 + half) * t.e,
            t.a,
            -t.e,
            win.cols(),
            win.y1 - win.y0,
            pixel_is_point,
        )
    }

    /// Horizontal shift grid (with subgrids) over `bbox`, or the whole file when `None`.
    ///
    /// `source_datum` is the datum the grid is registered for; when `None` it comes from the
    /// file ([`Self::source_datum`]), and a file without one is refused.
    pub fn horizontal(
        &self,
        bbox: Option<LonLatBox>,
        blocks: &Blocks<'_>,
        source_datum: Option<DatumCode>,
    ) -> Result<Option<ShiftGrid>, TilerError> {
        let datum = source_datum
            .or_else(|| self.source_datum())
            .ok_or_else(|| bad("cannot determine the grid's source datum (no source_crs_epsg_code or GeographicTypeGeoKey)"))?;
        self.assemble(
            bbox,
            blocks,
            false,
            |g, win, bands, mut planes| {
                let (w, n, sx, sy, wd, ht, pip) = Self::geometry(g, win);
                let lattice = GridLattice::new(w, n, sx, sy, wd, ht, pip).ok()?;
                match bands {
                    Bands::Angular {
                        lat,
                        lon,
                        lat_k,
                        lon_k,
                    } => {
                        let dlat = std::mem::take(&mut planes[lat])
                            .into_iter()
                            .map(|v| v * lat_k)
                            .collect();
                        let dlon = std::mem::take(&mut planes[lon])
                            .into_iter()
                            .map(|v| v * lon_k)
                            .collect();
                        ShiftGrid::new(lattice, datum, dlon, dlat).ok()
                    }
                    Bands::Metres { east, north } => {
                        let e = std::mem::take(&mut planes[east]);
                        let nn = std::mem::take(&mut planes[north]);
                        ShiftGrid::from_metres(lattice, datum, e, nn).ok()
                    }
                    Bands::Geoid { .. } => None,
                }
            },
            |g| g.lattice().step_lon_deg() * g.lattice().step_lat_deg(),
            |root, subs| root.with_subgrids(subs).map_err(bad),
        )
    }

    /// Geoid undulation grid (with subgrids) over `bbox`, or the whole file when `None`.
    pub fn geoid(
        &self,
        bbox: Option<LonLatBox>,
        blocks: &Blocks<'_>,
    ) -> Result<Option<GeoidGrid>, TilerError> {
        // Order grids by cell size through a side table: GeoidGrid keeps its geometry private.
        self.assemble(
            bbox,
            blocks,
            true,
            |g, win, bands, mut planes| {
                let (w, n, sx, sy, wd, ht, pip) = Self::geometry(g, win);
                let Bands::Geoid { band } = bands else {
                    return None;
                };
                let lattice = GridLattice::new(w, n, sx, sy, wd, ht, pip).ok()?;
                GeoidGrid::new(lattice, std::mem::take(&mut planes[band]))
                    .ok()
                    .map(|gg| (sx * sy, gg))
            },
            |(cell, _)| *cell,
            |(cell, root), subs| Ok((cell, root.with_subgrids(subs.into_iter().map(|(_, g)| g)))),
        )
        .map(|o| o.map(|(_, g)| g))
    }
}

/// Visit every block of `ifd` intersecting `win` as `(band0, offset, len)`.
fn for_each_block(ifd: &IfdMeta, win: Window, mut f: impl FnMut(usize, u64, u64)) {
    let (tw, th) = (
        ifd.tile_width.max(1) as usize,
        ifd.tile_height.max(1) as usize,
    );
    let across = (ifd.tiles_across as usize).max(1);
    let per_plane = across * ifd.tiles_down as usize;
    let planar = ifd.planar_config == PlanarConfig::Planar;
    for (k, (&off, &len)) in ifd
        .tile_offsets
        .iter()
        .zip(ifd.tile_byte_counts.iter())
        .enumerate()
    {
        let (band0, t) = if planar {
            (k / per_plane, k % per_plane)
        } else {
            (0, k % per_plane)
        };
        let (x0, y0) = ((t % across) * tw, (t / across) * th);
        if !win.touches(x0, y0, tw, th) || len == 0 {
            continue;
        }
        f(band0, off, u64::from(len));
    }
}

/// Decode the bands of grid `g` over `win` into row-major `f64` planes of the window size.
fn decode_window(
    blocks: &Blocks<'_>,
    g: &GridIfd,
    win: Window,
) -> Result<Vec<Vec<f64>>, TilerError> {
    let ifd = &g.index.ifds[0];
    let (w, h) = (ifd.width as usize, ifd.height as usize);
    let (ww, wh) = (win.cols(), win.y1 - win.y0);
    let n_bands = usize::from(ifd.samples_per_pixel);
    let (tw, th) = (ifd.tile_width as usize, ifd.tile_height as usize);
    let across = (ifd.tiles_across as usize).max(1);
    let per_plane = across * ifd.tiles_down as usize;
    let planar = ifd.planar_config == PlanarConfig::Planar;
    let mut planes = vec![vec![f64::NAN; ww * wh]; n_bands];
    for (k, (&off, &len)) in ifd
        .tile_offsets
        .iter()
        .zip(ifd.tile_byte_counts.iter())
        .enumerate()
    {
        let (band0, t) = if planar {
            (k / per_plane, k % per_plane)
        } else {
            (0, k % per_plane)
        };
        let (x0, y0) = ((t % across) * tw, (t / across) * th);
        if !win.touches(x0, y0, tw, th) || y0 >= h || x0 >= w || len == 0 {
            continue;
        }
        let rows = if ifd.is_stripped {
            (h - y0).min(th)
        } else {
            th
        };
        let chunk = blocks
            .get(off, u64::from(len))
            .ok_or_else(|| bad("truncated file or missing block"))?;
        let tile = cogzilla_codec::decode_tile_rows_exact(chunk, &ifd.layout, None, rows as u32)
            .map_err(bad)?;
        for (bi, band) in tile.bands.iter().enumerate() {
            let Some(plane) = planes.get_mut(band0 + bi) else {
                break;
            };
            let bw = band.width as usize;
            let get: Box<dyn Fn(usize) -> f64> =
                match (band.data.as_f32_slice(), band.data.as_f64_slice()) {
                    (Some(s), _) => Box::new(move |i| f64::from(s[i])),
                    (_, Some(s)) => Box::new(move |i| s[i]),
                    _ => return Err(bad("unexpected decoded sample type")),
                };
            for r in 0..rows.min(h - y0).min(band.height as usize) {
                let gy = y0 + r;
                if gy < win.y0 || gy >= win.y1 {
                    continue;
                }
                for c in 0..bw.min(w - x0) {
                    let Some(wx) = win.col_of(x0 + c) else {
                        continue;
                    };
                    plane[(gy - win.y0) * ww + wx] = get(r * bw + c);
                }
            }
        }
    }
    Ok(planes)
}

/// Parse a whole in-memory GTG file into a horizontal [`ShiftGrid`] (all grids and subgrids).
///
/// Bands are identified by their `GDAL_METADATA` `DESCRIPTION` (`latitude_offset` /
/// `longitude_offset`, or `easting_offset` / `northing_offset` in metres), never by position.
/// Angular offsets in arc-seconds (the default), degrees, or radians are normalised to
/// east/north-positive degrees. `source_datum` overrides the datum recorded in the file (see
/// [`GtgHeader::horizontal`]).
pub fn load_gtg_horizontal_grid(
    bytes: &[u8],
    source_datum: Option<DatumCode>,
) -> Result<ShiftGrid, TilerError> {
    let header = GtgHeader::parse_whole(bytes)?;
    header
        .horizontal(None, &Blocks::Whole(bytes), source_datum)?
        .ok_or_else(|| bad("no grids"))
}

/// Parse a whole in-memory vertical GTG file (`geoid_undulation`) into a [`GeoidGrid`].
pub fn load_gtg_geoid_grid(bytes: &[u8]) -> Result<GeoidGrid, TilerError> {
    let header = GtgHeader::parse_whole(bytes)?;
    header
        .geoid(None, &Blocks::Whole(bytes))?
        .ok_or_else(|| bad("no grids"))
}

/// Value of the default-domain, dataset-level (no `sample`) `GDAL_METADATA` item `name`.
fn dataset_item(xml: &str, name: &str) -> Option<String> {
    let mut rest = xml;
    while let Some(start) = rest.find("<Item") {
        rest = &rest[start + 5..];
        let open_end = rest.find('>')?;
        let attrs = &rest[..open_end];
        let body = &rest[open_end + 1..];
        let attr = |key: &str| -> Option<&str> {
            let at = attrs.find(&format!("{key}=\""))? + key.len() + 2;
            attrs[at..].split('"').next()
        };
        if attr("name").is_some_and(|n| n.eq_ignore_ascii_case(name))
            && attr("sample").is_none()
            && attr("domain").is_none_or(str::is_empty)
            && !attrs.ends_with('/')
        {
            let text = &body[..body.find("</Item>")?];
            return Some(
                text.replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&quot;", "\"")
                    .replace("&apos;", "'")
                    .replace("&amp;", "&"),
            );
        }
        rest = body;
    }
    None
}

/// Default `cdn.proj.org` grid bridging a geographic datum to WGS84 (or a WGS84-equivalent
/// realisation): NAD27, OSGB36, CH1903, and GDA94 → GDA2020.
pub fn default_grid_for(geographic_epsg: u16) -> Option<&'static str> {
    match geographic_epsg {
        4267 => Some("us_noaa_conus.tif"),
        4277 => Some("uk_os_OSTN15_NTv2_OSGBtoETRS.tif"),
        4149 => Some("ch_swisstopo_CHENyx06_ETRS.tif"),
        4283 => Some("au_icsm_GDA94_GDA2020_conformal.tif"),
        _ => None,
    }
}

/// The geographic CRS of the geodetic datum of `code` (from its EPSG definition), for the
/// datums that have a default grid. NAD83 codes never resolve to NAD27, CH1903+ never to CH1903.
fn base_geographic(code: u16) -> Option<u16> {
    match DatumCode::of_crs_epsg(u32::from(code))?.epsg() {
        6267 => Some(4267),
        6277 => Some(4277),
        6149 => Some(4149),
        6283 => Some(4283),
        _ => None,
    }
}

/// Where grid files come from.
#[derive(Debug, Clone, Default)]
pub struct GridSources {
    /// `COGZILLA_PROJ_DATA`: searched first for every grid file.
    pub proj_data: Option<PathBuf>,
    /// `COGZILLA_PROJ_NETWORK=true`: range-read missing grids from this trusted store.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub network: Option<Arc<RemoteGtg>>,
    /// `COGZILLA_PROJ_STRICT_GRIDS=true`: no Helmert fallback where a datum's grid is missing,
    /// whether the grid file is absent or only fails to cover a point.
    pub strict: bool,
}

impl GridSources {
    /// The local path of grid `file` (absolute, or relative to `proj_data`) when it exists.
    pub fn local_path(&self, file: &str) -> Option<PathBuf> {
        let path = match &self.proj_data {
            Some(dir) if Path::new(file).is_relative() => dir.join(file),
            _ => PathBuf::from(file),
        };
        path.is_file().then_some(path)
    }

    fn network_enabled(&self) -> bool {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.network.is_some()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            false
        }
    }
}

/// Maximum datasets whose grid-window state is remembered.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_PREPARED: usize = if cfg!(test) { 8 } else { 1024 };
/// Wait before refetching a grid window whose fetch failed.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PREPARE_RETRY: std::time::Duration =
    std::time::Duration::from_secs(if cfg!(test) { 0 } else { 30 });
/// Fetches per preparation while the grid file keeps changing under them.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const PREPARE_ATTEMPTS: usize = 3;

/// How a [`GridWindow::Fetching`] entry ended, as its waiters see it.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FetchEnd {
    Pending,
    /// The entry holds the outcome (or was dropped because there is nothing to fetch).
    Done,
    /// The leading open was cancelled; a waiter takes over.
    Cancelled,
    /// [`ShiftGridRegistry::forget`] dropped the dataset; waiters stop.
    Forgotten,
}

/// Network grid-window state of one dataset.
#[derive(Debug)]
enum GridWindow {
    /// One fetch in flight; other opens wait on `tx` for its [`FetchEnd`].
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    Fetching {
        epoch: u64,
        tx: Arc<tokio::sync::watch::Sender<FetchEnd>>,
    },
    /// Fetched from grid `generation`; `None`: no coverage there.
    #[cfg_attr(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    Ready {
        generation: u64,
        grid: Option<Arc<ShiftGrid>>,
    },
    /// Last fetch failed; retried after [`PREPARE_RETRY`], never a final answer.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    Failed { at: std::time::Instant },
}

/// Network grid windows per dataset id, at most [`MAX_PREPARED`] of them.
#[derive(Debug, Default)]
struct Prepared {
    windows: HashMap<u64, GridWindow>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    next_epoch: u64,
}

impl Prepared {
    /// The grid fetched for `cog_id` from `generation`, if any.
    fn ready(&self, cog_id: u64, generation: u64) -> Option<&Option<Arc<ShiftGrid>>> {
        match self.windows.get(&cog_id) {
            Some(GridWindow::Ready {
                generation: g,
                grid,
            }) if *g == generation => Some(grid),
            _ => None,
        }
    }
}

/// Ends a [`GridWindow::Fetching`] entry. While the entry is still this fetch's, stores
/// `outcome` (or removes the entry) and signals `end` to the waiters; a forgotten entry was
/// already signalled by [`ShiftGridRegistry::forget`]. Dropped unfinished (the leading open
/// was cancelled), it removes the entry and lets a waiter take over.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct FetchGuard<'a> {
    prepared: &'a Mutex<Prepared>,
    cog_id: u64,
    epoch: u64,
    tx: Arc<tokio::sync::watch::Sender<FetchEnd>>,
    outcome: Option<GridWindow>,
    end: FetchEnd,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for FetchGuard<'_> {
    fn drop(&mut self) {
        let mut p = self
            .prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(p.windows.get(&self.cog_id), Some(GridWindow::Fetching { epoch, .. }) if *epoch == self.epoch)
        {
            match self.outcome.take() {
                Some(w) => p.windows.insert(self.cog_id, w),
                None => p.windows.remove(&self.cog_id),
            };
            drop(p);
            self.tx.send_replace(self.end);
        }
    }
}

/// Horizontal shift grids keyed by the source CRS EPSG code they bridge to WGS84, plus the
/// vertical geoid grids, and where to find more. Clones share their fetched-grid caches.
#[derive(Debug, Default, Clone)]
pub struct ShiftGridRegistry {
    grids: HashMap<u16, Arc<ShiftGrid>>,
    /// Explicit or default `EPSG=file` entries not loaded locally (fetched lazily when networked).
    remote: HashMap<u16, String>,
    sources: GridSources,
    prepared: Arc<Mutex<Prepared>>,
    pub(crate) vertical: Arc<crate::vertical::GeoidRegistry>,
}

impl ShiftGridRegistry {
    pub fn insert(&mut self, epsg: u16, grid: Arc<ShiftGrid>) {
        self.grids.insert(epsg, grid);
    }

    pub fn get(&self, epsg: u16) -> Option<&Arc<ShiftGrid>> {
        self.grids.get(&epsg)
    }

    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
            && self.remote.is_empty()
            && !self.sources.network_enabled()
            && !self.sources.strict
    }

    /// Grid sources in effect.
    pub fn sources(&self) -> &GridSources {
        &self.sources
    }

    /// Changes whenever a network grid file changed generation; fold it into cached outputs
    /// that depend on grids.
    pub fn generation(&self) -> u64 {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if let Some(n) = &self.sources.network {
            return n.generation();
        }
        0
    }

    /// Load each `(epsg, file)` entry, resolving relative files against `proj_data`. Entries
    /// that fail to read or parse are skipped and reported as messages.
    pub fn load(proj_data: Option<&Path>, entries: &[(u16, String)]) -> (Self, Vec<String>) {
        Self::load_with(
            GridSources {
                proj_data: proj_data.map(Path::to_path_buf),
                ..GridSources::default()
            },
            entries,
        )
    }

    /// [`Self::load`] with network and strictness settings. Explicit entries load from disk
    /// when present; the default grid of each known datum (see [`default_grid_for`]) loads
    /// from `proj_data` when the file is there. Everything else is fetched lazily from the
    /// network store when one is configured, and never otherwise.
    pub fn load_with(sources: GridSources, entries: &[(u16, String)]) -> (Self, Vec<String>) {
        let mut reg = Self {
            sources,
            ..Self::default()
        };
        let mut errors = Vec::new();
        let mut wanted: Vec<(u16, String, bool)> =
            entries.iter().map(|(c, f)| (*c, f.clone(), true)).collect();
        for code in [4267, 4277, 4149, 4283] {
            if !entries.iter().any(|(c, _)| *c == code)
                && let Some(f) = default_grid_for(code)
            {
                wanted.push((code, f.to_string(), false));
            }
        }
        for (epsg, file, explicit) in wanted {
            match reg.sources.local_path(&file) {
                Some(path) => {
                    let loaded = std::fs::read(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|b| {
                            load_gtg_horizontal_grid(&b, DatumCode::of_crs_epsg(u32::from(epsg)))
                                .map_err(|e| e.to_string())
                        });
                    match loaded {
                        Ok(grid) => reg.insert(epsg, Arc::new(grid)),
                        Err(e) => {
                            errors.push(format!("EPSG:{epsg} grid '{}': {e}", path.display()))
                        }
                    }
                }
                None if reg.sources.network_enabled() => {
                    reg.remote.insert(epsg, file);
                }
                None if explicit => {
                    let shown = match &reg.sources.proj_data {
                        Some(dir) if Path::new(&file).is_relative() => dir.join(&file),
                        _ => PathBuf::from(&file),
                    };
                    errors.push(format!("EPSG:{epsg} grid '{}': not found", shown.display()));
                }
                None => {}
            }
        }
        (reg, errors)
    }

    /// The EPSG code (dataset geographic, projected, or model code, or the geographic CRS of
    /// their datum) a grid is registered for.
    fn grid_code(&self, model: &CrsModel, gk: &GeoKeys, has: impl Fn(u16) -> bool) -> Option<u16> {
        let codes = [
            gk.geographic_type,
            gk.projected_cs_type,
            model.epsg().and_then(|c| u16::try_from(c).ok()),
        ];
        codes
            .iter()
            .flatten()
            .copied()
            .find(|&c| has(c))
            .or_else(|| {
                codes
                    .iter()
                    .flatten()
                    .filter_map(|&c| base_geographic(c))
                    .find(|&c| has(c))
            })
    }

    /// The network grid file this dataset needs, when no local grid serves it.
    fn remote_code(&self, model: &CrsModel, gk: &GeoKeys) -> Option<u16> {
        if !self.sources.network_enabled()
            || self
                .grid_code(model, gk, |c| self.grids.contains_key(&c))
                .is_some()
        {
            return None;
        }
        self.grid_code(model, gk, |c| self.remote.contains_key(&c))
    }

    fn lock_prepared(&self) -> std::sync::MutexGuard<'_, Prepared> {
        // Every critical section leaves `Prepared` consistent, so a poisoned lock is still usable.
        self.prepared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Fetch (over the network store) the grid window covering a dataset, once per dataset and
    /// grid generation. A failed fetch is retried on a later open after a short wait, never pinned.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub async fn prepare(&self, cog: &cogzilla_io::OpenedCog) {
        let gk = &cog.index.geo_keys;
        if cog.index.georef != cogzilla_tiff::Georef::Affine {
            return;
        }
        let Ok(model) = CrsModel::from_geokeys(gk) else {
            return;
        };
        let Some(code) = self.remote_code(&model, gk) else {
            return;
        };
        let Some(network) = self.sources.network.as_ref() else {
            return;
        };
        let own_datum = own_datum_model(&model);
        let bbox = || dataset_lonlat_box(&cog.index, &own_datum, 0.25);
        self.prepare_window(network, cog.id, &self.remote[&code], bbox)
            .await;
    }

    /// [`Self::prepare`] once the grid file is known; `bbox` (the window) is only computed by
    /// the open that fetches. Concurrent opens of one dataset share a single fetch, a waiter
    /// takes over when the fetching open is cancelled, and a [`Self::forget`] meanwhile sticks.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    async fn prepare_window(
        &self,
        network: &RemoteGtg,
        cog_id: u64,
        file: &str,
        bbox: impl Fn() -> Option<LonLatBox>,
    ) {
        loop {
            let mut generation = network.generation();
            let lead = {
                let mut p = self.lock_prepared();
                match p.windows.get(&cog_id) {
                    Some(GridWindow::Ready { generation: g, .. }) if *g == generation => return,
                    Some(GridWindow::Failed { at }) if at.elapsed() < PREPARE_RETRY => return,
                    Some(GridWindow::Fetching { tx, .. }) => Err(tx.subscribe()),
                    _ => {
                        if p.windows.len() >= MAX_PREPARED && !p.windows.contains_key(&cog_id) {
                            // In-flight fetches keep their entries so their epochs still resolve.
                            p.windows
                                .retain(|_, w| matches!(w, GridWindow::Fetching { .. }));
                            if p.windows.len() >= MAX_PREPARED {
                                return; // Every slot is mid-fetch; a later open retries.
                            }
                        }
                        p.next_epoch += 1;
                        let epoch = p.next_epoch;
                        let tx = Arc::new(tokio::sync::watch::channel(FetchEnd::Pending).0);
                        p.windows.insert(
                            cog_id,
                            GridWindow::Fetching {
                                epoch,
                                tx: Arc::clone(&tx),
                            },
                        );
                        Ok((epoch, tx))
                    }
                }
            };
            let (epoch, tx) = match lead {
                Ok(lead) => lead,
                Err(mut rx) => match rx.wait_for(|e| *e != FetchEnd::Pending).await.map(|e| *e) {
                    Ok(FetchEnd::Cancelled) => continue,
                    _ => return,
                },
            };
            let mut guard = FetchGuard {
                prepared: &self.prepared,
                cog_id,
                epoch,
                tx,
                outcome: None,
                end: FetchEnd::Cancelled,
            };
            let Some(bbox) = bbox() else {
                guard.end = FetchEnd::Done;
                return;
            };
            for attempt in 1..=PREPARE_ATTEMPTS {
                let result = network.horizontal(file, bbox).await;
                // A fetch that found the file changed returns the new file's window: stamp it
                // with the new generation only after a re-read under that generation.
                let after = network.generation();
                if result.is_err() || after == generation || attempt == PREPARE_ATTEMPTS {
                    guard.outcome = Some(match result {
                        Ok(g) => GridWindow::Ready {
                            generation,
                            grid: g.map(Arc::new),
                        },
                        Err(_) => GridWindow::Failed {
                            at: std::time::Instant::now(),
                        },
                    });
                    break;
                }
                generation = after;
            }
            guard.end = FetchEnd::Done;
            return;
        }
    }

    /// Attach the grid registered for the dataset's geographic, projected, or model EPSG code
    /// (or a grid fetched for dataset `cog_id`).
    ///
    /// In strict mode nothing falls back to a Helmert approximation: a datum with a Helmert
    /// shift but no grid is rejected, a dataset whose `footprint` (lon/lat, own datum) the
    /// grid does not fully cover is rejected, and points outside the grid have no position.
    pub fn attach_for(
        &self,
        model: CrsModel,
        gk: &GeoKeys,
        cog_id: Option<u64>,
        footprint: Option<LonLatBox>,
    ) -> Result<CrsModel, CrsError> {
        match cog_id {
            Some(id) => Ok(self.attach_prepared(model, gk, id, footprint)?.0),
            None => self.attach_with(model, gk, None, footprint),
        }
    }

    /// [`Self::attach_for`] for dataset `cog_id`, from one snapshot of its prepared window.
    /// Also returns the grid generation the model may be cached under, or `None` while the
    /// dataset still awaits a network grid window (the model must not be cached).
    pub fn attach_prepared(
        &self,
        model: CrsModel,
        gk: &GeoKeys,
        cog_id: u64,
        footprint: Option<LonLatBox>,
    ) -> Result<(CrsModel, Option<u64>), CrsError> {
        let generation = self.generation();
        if self.is_empty() {
            return Ok((model, Some(generation)));
        }
        let fetched = self.lock_prepared().ready(cog_id, generation).cloned();
        let awaiting = fetched.is_none() && self.remote_code(&model, gk).is_some();
        let model = self.attach_with(model, gk, fetched.flatten(), footprint)?;
        Ok((model, (!awaiting).then_some(generation)))
    }

    fn attach_with(
        &self,
        model: CrsModel,
        gk: &GeoKeys,
        fetched: Option<Arc<ShiftGrid>>,
        footprint: Option<LonLatBox>,
    ) -> Result<CrsModel, CrsError> {
        if self.is_empty() {
            return Ok(model);
        }
        let local = self
            .grid_code(&model, gk, |c| self.grids.contains_key(&c))
            .and_then(|c| self.grids.get(&c).cloned());
        let refuse = |reason: &str| CrsError::Unsupported {
            reason: format!(
                "{reason} and COGZILLA_PROJ_STRICT_GRIDS=true forbids the Helmert fallback"
            ),
        };
        match local.or(fetched) {
            Some(g) if self.sources.strict => {
                if let Some([w, s, e, n]) = footprint {
                    let covered = (0..=8).all(|i| {
                        (0..=8).all(|j| {
                            let lon = w + (e - w) * f64::from(i) / 8.0;
                            let lat = s + (n - s) * f64::from(j) / 8.0;
                            g.forward(lon, lat).is_some()
                        })
                    });
                    if !covered {
                        return Err(refuse(
                            "the datum shift grid does not cover the whole dataset",
                        ));
                    }
                }
                model.with_shift_grid(g, GridFallback::Fail)
            }
            Some(g) => {
                // Keep any Helmert shift as the fallback outside the grid.
                let outside = model
                    .helmert()
                    .map_or(GridFallback::Identity, |h| GridFallback::Helmert(*h));
                model.with_shift_grid(g, outside)
            }
            None if self.sources.strict
                && matches!(model.datum_bridge(), DatumBridge::Helmert(_)) =>
            {
                Err(refuse("no datum shift grid is available"))
            }
            None => Ok(model),
        }
    }

    /// [`Self::attach_for`] without a dataset, keeping the model when strict mode rejects it.
    pub fn attach(&self, model: CrsModel, gk: &GeoKeys) -> CrsModel {
        match self.attach_for(model.clone(), gk, None, None) {
            Ok(m) => m,
            Err(_) => model,
        }
    }

    /// Drop the fetched window of a dataset (on eviction).
    pub fn forget(&self, cog_id: u64) {
        let removed = self.lock_prepared().windows.remove(&cog_id);
        // Waiters on a forgotten fetch stop now rather than when that fetch ends.
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if let Some(GridWindow::Fetching { tx, .. }) = removed {
            tx.send_replace(FetchEnd::Forgotten);
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        drop(removed);
    }
}

/// `model` without its datum bridge: lon/lat in the dataset's own datum.
pub(crate) fn own_datum_model(model: &CrsModel) -> CrsModel {
    CrsModel::new(model.projection().clone())
}

/// Lon/lat box (in the dataset's own datum, from `model`) of a dataset's footprint, widened by
/// `margin` degrees.
pub fn dataset_lonlat_box(
    index: &cogzilla_tiff::CogIndex,
    model: &CrsModel,
    margin: f64,
) -> Option<LonLatBox> {
    let ifd = index.ifds.first()?;
    let t = ifd.pixel_to_crs;
    let (w, h) = (f64::from(ifd.width), f64::from(ifd.height));
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for i in 0..=8 {
        for j in 0..=8 {
            let (px, py) = (w * f64::from(i) / 8.0, h * f64::from(j) / 8.0);
            let (x, y) = (t.a * px + t.b * py + t.c, t.d * px + t.e * py + t.f);
            let (lon, lat) = model.to_lonlat_deg_raw(x, y);
            if lon.is_finite() && lat.is_finite() {
                b = [b[0].min(lon), b[1].min(lat), b[2].max(lon), b[3].max(lat)];
            }
        }
    }
    b[0].is_finite()
        .then_some([b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin])
}

#[cfg(test)]
mod tests;
