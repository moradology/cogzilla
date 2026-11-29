//! Pure synchronous, transport-free PROJ GeoTIFF Deformation / Geodetic Translation Grid
//! (GTG) evaluator and datum-shift abstractions.

use std::sync::Arc;

use cogzilla_raster::Affine2D;
use cogzilla_tiff::{GeoKeys, GtgIfdMeta, GtgIndex, IfdMeta};

use crate::crs::CrsModel;
use crate::ellipsoid::{Ellipsoid, HelmertTransform};

/// Tolerance for fixed-point inverse iteration (`1e-12 rad`, < 0.006 mm on Earth).
pub const INVERSE_TOL_RAD: f64 = 1e-12;
const INVERSE_TOL_DEG: f64 = INVERSE_TOL_RAD * (180.0 / std::f64::consts::PI);
const MAX_INVERSE_ITERS: usize = 10;

/// Synchronous datum and vertical geoid shift evaluator.
///
/// Implementations live either in-memory (`GtgGrid` in `cogzilla-proj`) or wrap pre-fetched
/// `CogStore` blocks without performing any async I/O inside `CoordPlan::build`.
pub trait ShiftGrid: std::fmt::Debug + Send + Sync {
    /// Forward horizontal shift `(dlon_deg, dlat_deg)` evaluated at `(lon_deg, lat_deg)`
    /// in the grid's native direction (`dst = src + shift`).
    fn shift_deg(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)>;

    /// Vertical geoid undulation `N` in metres at `(lon_deg, lat_deg)`
    /// (`H_ortho = h_ellip - N`, `h_ellip = H_ortho + N`).
    fn vertical_offset_m(&self, lon_deg: f64, lat_deg: f64) -> Option<f64>;

    /// Returns `true` when the grid stores `WGS84 -> local_datum` (e.g. OSTN15
    /// `ETRS89 -> OSGB36`) instead of `local_datum -> WGS84` (e.g. NADCON5, GDA94 -> GDA2020).
    fn is_wgs84_to_local(&self) -> bool {
        false
    }

    /// Transform `(lon_deg, lat_deg)` from local datum to WGS84.
    fn datum_to_wgs84_deg(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if self.is_wgs84_to_local() {
            fixed_point_inverse(self, lon_deg, lat_deg)
        } else {
            let (dlon, dlat) = self.shift_deg(lon_deg, lat_deg)?;
            Some((lon_deg + dlon, lat_deg + dlat))
        }
    }

    /// Transform `(lon_deg, lat_deg)` from WGS84 to local datum.
    fn wgs84_to_datum_deg(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if self.is_wgs84_to_local() {
            let (dlon, dlat) = self.shift_deg(lon_deg, lat_deg)?;
            Some((lon_deg + dlon, lat_deg + dlat))
        } else {
            fixed_point_inverse(self, lon_deg, lat_deg)
        }
    }
}

/// Invert `x_dst = x_src + delta(x_src)` to `1e-12 rad` using fixed-point iteration
/// (`x_{k+1} = x_dst - delta(x_k)`), converging in 3–4 iterations for smooth geodetic grids.
#[inline]
pub fn fixed_point_inverse<G: ShiftGrid + ?Sized>(
    grid: &G,
    dst_lon_deg: f64,
    dst_lat_deg: f64,
) -> Option<(f64, f64)> {
    if !dst_lon_deg.is_finite() || !dst_lat_deg.is_finite() {
        return None;
    }
    let mut lon = dst_lon_deg;
    let mut lat = dst_lat_deg;
    for _ in 0..MAX_INVERSE_ITERS {
        let (dlon, dlat) = grid.shift_deg(lon, lat)?;
        let next_lon = dst_lon_deg - dlon;
        let next_lat = dst_lat_deg - dlat;
        let err = (next_lon - lon).abs().max((next_lat - lat).abs());
        lon = next_lon;
        lat = next_lat;
        if err < INVERSE_TOL_DEG {
            break;
        }
    }
    Some((lon, lat))
}

/// Datum transformation between a local datum and WGS84: either a built-in 7-parameter
/// Helmert shift or a PROJ GTG shift grid (with optional Helmert fallback outside grid bounds).
#[derive(Debug, Clone)]
pub enum DatumShift {
    Helmert(HelmertTransform),
    Grid {
        grid: Arc<dyn ShiftGrid + Send + Sync>,
        fallback: Option<HelmertTransform>,
    },
}

impl DatumShift {
    #[inline]
    pub fn datum_to_wgs84_deg(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        match self {
            Self::Helmert(h) => h.datum_to_wgs84_deg(lon_deg, lat_deg),
            Self::Grid { grid, fallback } => {
                if let Some(pt) = grid.datum_to_wgs84_deg(lon_deg, lat_deg) {
                    pt
                } else if let Some(h) = fallback {
                    h.datum_to_wgs84_deg(lon_deg, lat_deg)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
        }
    }

    #[inline]
    pub fn wgs84_to_datum_deg(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        match self {
            Self::Helmert(h) => h.wgs84_to_datum_deg(lon_deg, lat_deg),
            Self::Grid { grid, fallback } => {
                if let Some(pt) = grid.wgs84_to_datum_deg(lon_deg, lat_deg) {
                    pt
                } else if let Some(h) = fallback {
                    h.wgs84_to_datum_deg(lon_deg, lat_deg)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
        }
    }
}

/// Supported vertical datum / geoid models for `?vertical_datum=`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerticalDatum {
    Ellipsoid,
    Egm2008,
    Egm96,
    Geoid18,
    Osgm15,
}

impl VerticalDatum {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ellipsoid" | "wgs84" | "epsg:4979" | "4979" => Some(Self::Ellipsoid),
            "egm2008" | "egm08" | "epsg:3855" | "3855" => Some(Self::Egm2008),
            "egm96" | "epsg:5773" | "5773" => Some(Self::Egm96),
            "geoid18" | "navd88" | "epsg:5703" | "5703" => Some(Self::Geoid18),
            "osgm15" | "odn" | "epsg:5701" | "5701" => Some(Self::Osgm15),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ellipsoid => "ellipsoid",
            Self::Egm2008 => "egm2008",
            Self::Egm96 => "egm96",
            Self::Geoid18 => "geoid18",
            Self::Osgm15 => "osgm15",
        }
    }

    /// Candidate PROJ GTG GeoTIFF filenames in priority order.
    pub fn grid_candidates(&self) -> &'static [&'static str] {
        match self {
            Self::Ellipsoid => &[],
            Self::Egm2008 => &["us_nga_egm08_25.tif", "us_nga_egm2008_1.tif"],
            Self::Egm96 => &["us_nga_egm96_15.tif"],
            Self::Geoid18 => &["us_noaa_g2018u0.tif"],
            Self::Osgm15 => &["uk_os_OSGM15_GB.tif", "uk_os_OSTN15_NTv2_OSGBtoETRS.tif"],
        }
    }
}

/// Static specification mapping an EPSG code or GeoKeys datum to its PROJ GTG grid(s).
#[derive(Debug, Clone, Copy)]
pub struct DatumGridSpec {
    /// Candidate PROJ grid filenames (checked in order against `COGZILLA_PROJ_DATA` / CDN).
    pub grid_candidates: &'static [&'static str],
    /// Built-in 7-parameter Helmert fallback when offline and strict grids are disabled.
    pub helmert_fallback: Option<HelmertTransform>,
    /// True if the offline CRS without any grid is already treated as WGS84-like (e.g. GDA94).
    pub is_wgs84_like_offline: bool,
}

impl DatumGridSpec {
    /// Pick the best candidate filename list given an approximate WGS84 `[min_lon, min_lat, max_lon, max_lat]`
    /// bounding box (e.g., selecting Alaska/Hawaii vs CONUS for NAD27).
    pub fn candidates_for_bounds(&self, bounds: [f64; 4]) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = self.grid_candidates.to_vec();
        if self
            .grid_candidates
            .first()
            .is_some_and(|g| g.contains("nadcon5_nad27"))
        {
            let cx = 0.5 * (bounds[0] + bounds[2]);
            let cy = 0.5 * (bounds[1] + bounds[3]);
            if cx.is_finite() && cy.is_finite() {
                if cy > 50.0 && cx < -128.0 {
                    out = vec![
                        "us_noaa_nadcon5_nad27_nad83_1986_alaska.tif",
                        "us_noaa_alaska.tif",
                        "us_noaa_nadcon5_nad27_nad83_1986_conus.tif",
                    ];
                } else if (15.0..=25.0).contains(&cy) && (-163.0..=-152.0).contains(&cx) {
                    out = vec![
                        "us_noaa_nadcon5_nad27_nad83_1986_hawaii.tif",
                        "us_noaa_hawaii.tif",
                        "us_noaa_nadcon5_nad27_nad83_1986_conus.tif",
                    ];
                }
            }
        }
        out
    }
}

/// Pure metadata lookup: map an EPSG code to its PROJ GTG grid specification (if datum-shifted
/// or grid-backed).
pub fn grid_spec_for_epsg(code: u16) -> Option<DatumGridSpec> {
    match code {
        // NAD27 Geographic & UTM zones 1N–23N
        4267 | 26701..=26723 => Some(DatumGridSpec {
            grid_candidates: &[
                "us_noaa_nadcon5_nad27_nad83_1986_conus.tif",
                "us_noaa_conus.tif",
            ],
            helmert_fallback: Some(HelmertTransform::NAD27_TO_WGS84),
            is_wgs84_like_offline: false,
        }),
        // OSGB36 Geographic & British National Grid
        4277 | 27700 => Some(DatumGridSpec {
            grid_candidates: &["uk_os_OSTN15_NTv2_OSGBtoETRS.tif"],
            helmert_fallback: Some(HelmertTransform::OSGB36_TO_WGS84),
            is_wgs84_like_offline: false,
        }),
        // Amersfoort Geographic & Dutch RD New
        4289 | 28992 => Some(DatumGridSpec {
            grid_candidates: &["nl_nsgi_rdtrans2018.tif"],
            helmert_fallback: Some(HelmertTransform::AMERSFOORT_TO_WGS84),
            is_wgs84_like_offline: false,
        }),
        // CH1903 / CH1903+ Geographic, LV95, LV03
        4149 | 4150 | 2056 | 21781 => Some(DatumGridSpec {
            grid_candidates: &["ch_swisstopo_CHENyx06a.tif", "ch_swisstopo_CHENyx06_ETRS.tif"],
            helmert_fallback: Some(HelmertTransform::CH1903_TO_WGS84),
            is_wgs84_like_offline: false,
        }),
        // GDA94 Geographic, MGA94 zones 48-58, Australian Albers, GA Lambert (~1.8 m tectonic offset vs GDA2020/WGS84)
        4283 | 28348..=28358 | 3577 | 3112 => Some(DatumGridSpec {
            grid_candidates: &[
                "au_icsm_GDA94_GDA2020_conformal_and_distortion.tif",
                "au_icsm_GDA94_GDA2020_conformal.tif",
            ],
            helmert_fallback: None,
            is_wgs84_like_offline: true,
        }),
        // Grid-only datums (no Helmert fallback; 400 when offline):
        // NTF Geographic
        4275 => Some(DatumGridSpec {
            grid_candidates: &["fr_ign_ntf_r93.tif"],
            helmert_fallback: None,
            is_wgs84_like_offline: false,
        }),
        // ED50 Geographic & UTM zones 28N-38N
        4230 | 23028..=23038 => Some(DatumGridSpec {
            grid_candidates: &["es_ign_ed50_etrs89_peninsula.tif"],
            helmert_fallback: None,
            is_wgs84_like_offline: false,
        }),
        // NZGD49 Geographic
        4272 => Some(DatumGridSpec {
            grid_candidates: &["nz_linz_nzgd2kgrid0005.tif"],
            helmert_fallback: None,
            is_wgs84_like_offline: false,
        }),
        _ => None,
    }
}

/// Pure metadata lookup from GeoTIFF `GeoKeys`.
pub fn grid_spec_for_geo_keys(gk: &GeoKeys) -> Option<DatumGridSpec> {
    if let Some(pcs) = gk.projected_cs_type.filter(|&c| c != 32767)
        && let Some(spec) = grid_spec_for_epsg(pcs)
    {
        return Some(spec);
    }
    if let Some(gcs) = gk.geographic_type.filter(|&c| c != 32767)
        && let Some(spec) = grid_spec_for_epsg(gcs)
    {
        return Some(spec);
    }
    match gk.geodetic_datum {
        Some(6267) => grid_spec_for_epsg(4267),
        Some(6277) => grid_spec_for_epsg(4277),
        Some(6289) => grid_spec_for_epsg(4289),
        Some(6149) => grid_spec_for_epsg(4149),
        Some(6150) => grid_spec_for_epsg(4150),
        Some(6283) => grid_spec_for_epsg(4283),
        Some(6275) => grid_spec_for_epsg(4275),
        Some(6230) => grid_spec_for_epsg(4230),
        Some(6272) => grid_spec_for_epsg(4272),
        _ => None,
    }
}

/// Construct an unshifted base [`CrsModel`] on the local ellipsoid for grid-only datums
/// when a GTG shift grid is available (otherwise `CrsModel::from_geo_keys` / `from_epsg`
/// refuses them with `ProjError::UnsupportedCrs`).
pub fn base_model_for_grid_only_epsg(code: u16) -> Option<CrsModel> {
    match code {
        4275 | 4230 | 4272 => Some(CrsModel::Geographic),
        23028..=23038 => {
            let zone = (code - 23000) as u8;
            Some(CrsModel::TransverseMercator(crate::ellipsoid::TransverseMercator::utm(
                Ellipsoid::new(6_378_388.0, 297.0), // International 1924
                zone,
                false,
            )))
        }
        _ => None,
    }
}

/// Construct an unshifted base [`CrsModel`] and [`DatumGridSpec`] from `GeoKeys` for
/// grid-only datums when a GTG shift grid is available.
pub fn base_model_for_grid_only_geo_keys(gk: &GeoKeys) -> Option<(CrsModel, DatumGridSpec)> {
    if let Some(pcs) = gk.projected_cs_type.filter(|&c| c != 32767)
        && let (Some(base), Some(spec)) = (base_model_for_grid_only_epsg(pcs), grid_spec_for_epsg(pcs))
    {
        return Some((base, spec));
    }
    if gk.proj_coord_trans.is_none()
        && (gk.model_type == Some(2) || (gk.model_type.is_none() && gk.geographic_type.is_some()))
        && let Some(gcs) = gk.geographic_type.filter(|&c| c != 32767)
        && let (Some(base), Some(spec)) = (base_model_for_grid_only_epsg(gcs), grid_spec_for_epsg(gcs))
    {
        return Some((base, spec));
    }
    None
}

/// Unit of offset values stored in a GTG band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GtgUnit {
    ArcSeconds,
    Degrees,
    Radians,
    Metres,
}

impl GtgUnit {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "arc-second" | "arc-seconds" | "arcsec" | "arc-sec" | "second" | "seconds" => {
                Some(Self::ArcSeconds)
            }
            "degree" | "degrees" | "deg" => Some(Self::Degrees),
            "radian" | "radians" | "rad" => Some(Self::Radians),
            "metre" | "metres" | "meter" | "meters" | "m" => Some(Self::Metres),
            _ => None,
        }
    }
}

/// Physical meaning of a GTG band parsed from `GDAL_METADATA` (`DESCRIPTION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GtgChannel {
    LatitudeOffset,
    LongitudeOffset,
    EastingOffset,
    NorthingOffset,
    GeoidUndulation,
    Ignore,
}

impl GtgChannel {
    pub fn from_description(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if s.contains("latitude") || s == "dlat" || s == "lat_offset" {
            Some(Self::LatitudeOffset)
        } else if s.contains("longitude") || s == "dlon" || s == "lon_offset" {
            Some(Self::LongitudeOffset)
        } else if s.contains("easting") || s == "deast" || s == "east_offset" {
            Some(Self::EastingOffset)
        } else if s.contains("northing") || s == "dnorth" || s == "north_offset" {
            Some(Self::NorthingOffset)
        } else if s.contains("geoid") || s.contains("undulation") || s.contains("vertical_offset") || s.contains("hydroid") {
            Some(Self::GeoidUndulation)
        } else if s.contains("accuracy") || s.contains("stddev") || s.contains("error") {
            Some(Self::Ignore)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BandSpec {
    channel: GtgChannel,
    unit: GtgUnit,
    sign: f64,
    scale: f64,
    offset: f64,
}

/// One in-memory (or partially populated tile-cached) subgrid within a [`GtgGrid`].
#[derive(Debug, Clone)]
pub struct GtgSubgrid {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub samples_per_pixel: u16,
    pub pixel_to_crs: Affine2D,
    pub crs_to_pixel: Affine2D,
    pub nodata: Option<f64>,
    pub parent_index: Option<usize>,
    pub children: Vec<usize>,
    bands: Vec<BandSpec>,
    /// True when the subgrid spans 360° of longitude (e.g. `0..360` global geoid grids).
    pub is_global_lon: bool,
    /// True when a geographic subgrid expresses longitudes in `[0, 360]` (including regional subsets like CONUS `230..300`).
    pub uses_0_360: bool,
    min_node_lon: f64,
    /// Per-tile decoded `f64` blocks in band-major layout: `band * (tile_w * tile_h) + py * tile_w + px`.
    /// Indexed by `ty * tiles_across + tx`. Untouched tiles remain `None`.
    tiles: Vec<Option<Arc<[f64]>>>,
}

impl GtgSubgrid {
    /// Construct a [`GtgSubgrid`] from parsed TIFF/GTG metadata and sparse populated tile blocks.
    pub fn new(
        ifd: &IfdMeta,
        meta: &GtgIfdMeta,
        tiles: Vec<Option<Arc<[f64]>>>,
    ) -> Self {
        let n_bands = ifd.samples_per_pixel as usize;
        let is_vertical_type = meta
            .dataset_metadata
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("TYPE") && v.to_ascii_uppercase().contains("VERTICAL"));
        let positive_attr = meta
            .dataset_metadata
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("positive"))
            .map(|(_, v)| v.to_ascii_lowercase());

        let mut bands = Vec::with_capacity(n_bands);
        for b in 0..n_bands {
            let desc = meta.band_descriptions.get(b).map(String::as_str).unwrap_or("");
            let b_meta = meta.band_metadata.get(b).map(Vec::as_slice).unwrap_or(&[]);
            let unit_str = b_meta
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("UNIT"))
                .map(|(_, v)| v.as_str())
                .or_else(|| {
                    meta.dataset_metadata
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("UNIT"))
                        .map(|(_, v)| v.as_str())
                });
            let band_positive = b_meta
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("positive"))
                .map(|(_, v)| v.to_ascii_lowercase())
                .or_else(|| positive_attr.clone());

            let channel = GtgChannel::from_description(desc).unwrap_or({
                if is_vertical_type || n_bands == 1 {
                    GtgChannel::GeoidUndulation
                } else if b == 0 {
                    GtgChannel::LatitudeOffset
                } else if b == 1 {
                    GtgChannel::LongitudeOffset
                } else {
                    GtgChannel::Ignore
                }
            });

            let default_unit = match channel {
                GtgChannel::GeoidUndulation | GtgChannel::EastingOffset | GtgChannel::NorthingOffset => {
                    GtgUnit::Metres
                }
                GtgChannel::LatitudeOffset | GtgChannel::LongitudeOffset | GtgChannel::Ignore => {
                    GtgUnit::ArcSeconds
                }
            };
            let unit = unit_str.and_then(GtgUnit::parse).unwrap_or(default_unit);

            let sign = match (channel, band_positive.as_deref()) {
                (GtgChannel::LongitudeOffset | GtgChannel::EastingOffset, Some("west")) => -1.0,
                (GtgChannel::LatitudeOffset | GtgChannel::NorthingOffset, Some("south")) => -1.0,
                (GtgChannel::GeoidUndulation, Some("down")) => -1.0,
                _ => 1.0,
            };

            bands.push(BandSpec {
                channel,
                unit,
                sign,
                scale: meta.scales.get(b).copied().unwrap_or(1.0),
                offset: meta.offsets.get(b).copied().unwrap_or(0.0),
            });
        }

        let (is_global_lon, uses_0_360, min_node_lon) = geographic_0_360_flags(ifd);

        Self {
            width: ifd.width,
            height: ifd.height,
            tile_width: ifd.tile_width,
            tile_height: ifd.tile_height,
            tiles_across: ifd.tiles_across,
            tiles_down: ifd.tiles_down,
            samples_per_pixel: ifd.samples_per_pixel,
            pixel_to_crs: ifd.pixel_to_crs,
            crs_to_pixel: ifd.crs_to_pixel,
            nodata: meta.nodata_f64,
            parent_index: meta.parent_index,
            children: meta.children.clone(),
            bands,
            is_global_lon,
            uses_0_360,
            min_node_lon,
            tiles,
        }
    }

    #[inline]
    fn read_sample(&self, col: u32, row: u32, band: usize) -> Option<f64> {
        let tx = col / self.tile_width;
        let ty = row / self.tile_height;
        let tidx = (ty as usize) * (self.tiles_across as usize) + (tx as usize);
        let tile = self.tiles.get(tidx)?.as_ref()?;
        let lx = (col - tx * self.tile_width) as usize;
        let ly = (row - ty * self.tile_height) as usize;
        let tile_px = (self.tile_width as usize) * (self.tile_height as usize);
        let raw = *tile.get(band * tile_px + ly * (self.tile_width as usize) + lx)?;
        if !raw.is_finite() {
            return None;
        }
        if let Some(nd) = self.nodata
            && nd.is_finite()
            && (raw - nd).abs() <= 1e-12 * nd.abs().max(1.0)
        {
            return None;
        }
        let spec = self.bands[band];
        Some(raw * spec.scale + spec.offset)
    }

    #[inline]
    fn bilinear_band(&self, c0: u32, c1: u32, r0: u32, r1: u32, fx: f64, fy: f64, band: usize) -> Option<f64> {
        let v00 = self.read_sample(c0, r0, band)?;
        let v10 = self.read_sample(c1, r0, band)?;
        let v01 = self.read_sample(c0, r1, band)?;
        let v11 = self.read_sample(c1, r1, band)?;
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        Some(top + (bot - top) * fy)
    }

    #[inline]
    fn grid_indices(
        &self,
        x: f64,
        y: f64,
        interp_is_projected: bool,
    ) -> Option<(u32, u32, u32, u32, f64, f64)> {
        if !x.is_finite() || !y.is_finite() || self.width == 0 || self.height == 0 {
            return None;
        }
        let wx = if !interp_is_projected && (self.is_global_lon || self.uses_0_360) {
            self.min_node_lon + (x - self.min_node_lon).rem_euclid(360.0)
        } else {
            x
        };
        let (col, row) = self.crs_to_pixel.forward(wx, y);
        // Sample nodes sit at pixel centers (col = i + 0.5, row = j + 0.5).
        let u = col - 0.5;
        let v = row - 0.5;
        let (c0, c1, fx) = if self.is_global_lon {
            let w_i = self.width as i64;
            let c0_raw = u.floor() as i64;
            let fx = u - (c0_raw as f64);
            let c0 = c0_raw.rem_euclid(w_i) as u32;
            let c1 = (c0_raw + 1).rem_euclid(w_i) as u32;
            (c0, c1, fx)
        } else {
            let max_u = (self.width - 1) as f64;
            if u < -1e-9 || u > max_u + 1e-9 {
                return None;
            }
            let uc = u.clamp(0.0, max_u);
            let c0 = (uc.floor() as u32).min(self.width - 1);
            let c1 = (c0 + 1).min(self.width - 1);
            (c0, c1, uc - c0 as f64)
        };
        let max_v = (self.height - 1) as f64;
        let v_tol = if self.is_global_lon { 1e-6 } else { 1e-9 };
        if v < -v_tol || v > max_v + v_tol {
            return None;
        }
        let vc = v.clamp(0.0, max_v);
        let r0 = (vc.floor() as u32).min(self.height - 1);
        let r1 = (r0 + 1).min(self.height - 1);
        let fy = vc - r0 as f64;
        Some((c0, c1, r0, r1, fx, fy))
    }

    /// Evaluate horizontal shift at grid coordinates `(x, y)` and nominal latitude `lat_deg`
    /// (used for converting metre offsets in geographic space).
    /// Returns `Some((dx, dy, in_projected_metres))`.
    fn sample_horizontal_at(&self, x: f64, y: f64, lat_deg: f64, interp_is_projected: bool) -> Option<(f64, f64, bool)> {
        let (c0, c1, r0, r1, fx, fy) = self.grid_indices(x, y, interp_is_projected)?;
        let mut dlon_deg = None;
        let mut dlat_deg = None;
        let mut de_m = None;
        let mut dn_m = None;

        for (b_idx, spec) in self.bands.iter().enumerate() {
            let val = match spec.channel {
                GtgChannel::LongitudeOffset
                | GtgChannel::LatitudeOffset
                | GtgChannel::EastingOffset
                | GtgChannel::NorthingOffset => self.bilinear_band(c0, c1, r0, r1, fx, fy, b_idx)? * spec.sign,
                GtgChannel::GeoidUndulation | GtgChannel::Ignore => continue,
            };
            match (spec.channel, spec.unit) {
                (GtgChannel::LongitudeOffset, GtgUnit::ArcSeconds) => dlon_deg = Some(val / 3600.0),
                (GtgChannel::LongitudeOffset, GtgUnit::Degrees) => dlon_deg = Some(val),
                (GtgChannel::LongitudeOffset, GtgUnit::Radians) => dlon_deg = Some(val.to_degrees()),
                (GtgChannel::LongitudeOffset, GtgUnit::Metres) => {
                    let (m_lon, _) = Ellipsoid::WGS84.meters_per_degree(lat_deg);
                    dlon_deg = Some(val / m_lon);
                }
                (GtgChannel::LatitudeOffset, GtgUnit::ArcSeconds) => dlat_deg = Some(val / 3600.0),
                (GtgChannel::LatitudeOffset, GtgUnit::Degrees) => dlat_deg = Some(val),
                (GtgChannel::LatitudeOffset, GtgUnit::Radians) => dlat_deg = Some(val.to_degrees()),
                (GtgChannel::LatitudeOffset, GtgUnit::Metres) => {
                    let (_, m_lat) = Ellipsoid::WGS84.meters_per_degree(lat_deg);
                    dlat_deg = Some(val / m_lat);
                }
                (GtgChannel::EastingOffset, GtgUnit::Metres) => de_m = Some(val),
                (GtgChannel::NorthingOffset, GtgUnit::Metres) => dn_m = Some(val),
                (GtgChannel::EastingOffset, GtgUnit::ArcSeconds) => dlon_deg = Some(val / 3600.0),
                (GtgChannel::EastingOffset, GtgUnit::Degrees) => dlon_deg = Some(val),
                (GtgChannel::EastingOffset, GtgUnit::Radians) => dlon_deg = Some(val.to_degrees()),
                (GtgChannel::NorthingOffset, GtgUnit::ArcSeconds) => dlat_deg = Some(val / 3600.0),
                (GtgChannel::NorthingOffset, GtgUnit::Degrees) => dlat_deg = Some(val),
                (GtgChannel::NorthingOffset, GtgUnit::Radians) => dlat_deg = Some(val.to_degrees()),
                _ => {}
            }
        }

        if let (Some(dx), Some(dy)) = (de_m, dn_m) {
            if interp_is_projected {
                return Some((dx, dy, true));
            }
            let (m_lon, m_lat) = Ellipsoid::WGS84.meters_per_degree(lat_deg);
            return Some((dx / m_lon, dy / m_lat, false));
        }
        Some((dlon_deg?, dlat_deg?, false))
    }

    fn sample_vertical_at(&self, x: f64, y: f64, interp_is_projected: bool) -> Option<f64> {
        let (c0, c1, r0, r1, fx, fy) = self.grid_indices(x, y, interp_is_projected)?;
        for (b_idx, spec) in self.bands.iter().enumerate() {
            if spec.channel == GtgChannel::GeoidUndulation {
                let v = self.bilinear_band(c0, c1, r0, r1, fx, fy, b_idx)?;
                return Some(v * spec.sign);
            }
        }
        None
    }
}

/// Complete multi-subgrid PROJ GTG grid evaluator (horizontal datum shifts and/or vertical geoid).
#[derive(Debug, Clone)]
pub struct GtgGrid {
    pub subgrids: Vec<GtgSubgrid>,
    pub wgs84_to_local: bool,
    /// Optional projected interpolation CRS (e.g., for grids indexed in projected eastings/northings).
    pub interp_crs: Option<Box<CrsModel>>,
}

impl GtgGrid {
    /// Build a [`GtgGrid`] from a parsed [`GtgIndex`] and a tile-population callback
    /// `(subgrid_idx, tx, ty) -> Option<Arc<[f64]>>` (band-major decoded tile samples).
    pub fn from_gtg_index_with<F>(
        index: &GtgIndex,
        interp_crs: Option<CrsModel>,
        mut fetch_tile: F,
    ) -> Self
    where
        F: FnMut(usize, u32, u32) -> Option<Arc<[f64]>>,
    {
        let mut subgrids = Vec::with_capacity(index.subgrids.len());
        for (s_idx, meta) in index.subgrids.iter().enumerate() {
            let ifd = &index.cog_index.ifds[meta.ifd_index];
            let n_tiles = (ifd.tiles_across as usize).saturating_mul(ifd.tiles_down as usize);
            let mut tiles = Vec::with_capacity(n_tiles);
            for ty in 0..ifd.tiles_down {
                for tx in 0..ifd.tiles_across {
                    tiles.push(fetch_tile(s_idx, tx, ty));
                }
            }
            subgrids.push(GtgSubgrid::new(ifd, meta, tiles));
        }

        let wgs84_to_local = detect_wgs84_to_local(&index.subgrids[0].dataset_metadata);
        let resolved_interp = interp_crs.or_else(|| detect_interp_crs(&index.subgrids[0]));

        Self {
            subgrids,
            wgs84_to_local,
            interp_crs: resolved_interp.map(Box::new),
        }
    }

    pub fn with_wgs84_to_local(mut self, wgs84_to_local: bool) -> Self {
        self.wgs84_to_local = wgs84_to_local;
        self
    }

    fn sample_horizontal_node(
        &self,
        idx: usize,
        x: f64,
        y: f64,
        lat_deg: f64,
    ) -> Option<(f64, f64, bool)> {
        let sub = &self.subgrids[idx];
        for &child_idx in &sub.children {
            if let Some(res) = self.sample_horizontal_node(child_idx, x, y, lat_deg) {
                return Some(res);
            }
        }
        sub.sample_horizontal_at(x, y, lat_deg, self.interp_crs.is_some())
    }

    fn sample_vertical_node(&self, idx: usize, x: f64, y: f64) -> Option<f64> {
        let sub = &self.subgrids[idx];
        for &child_idx in &sub.children {
            if let Some(res) = self.sample_vertical_node(child_idx, x, y) {
                return Some(res);
            }
        }
        sub.sample_vertical_at(x, y, self.interp_crs.is_some())
    }
}

impl ShiftGrid for GtgGrid {
    fn shift_deg(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let (qx, qy) = if let Some(ref crs) = self.interp_crs {
            crs.from_lonlat_deg(lon_deg, lat_deg)
        } else {
            (lon_deg, lat_deg)
        };
        if !qx.is_finite() || !qy.is_finite() {
            return None;
        }
        for (idx, sub) in self.subgrids.iter().enumerate() {
            if sub.parent_index.is_some() {
                continue;
            }
            if let Some((dx, dy, in_proj_m)) = self.sample_horizontal_node(idx, qx, qy, lat_deg) {
                if in_proj_m {
                    let crs = self.interp_crs.as_ref()?;
                    let (lon2, lat2) = crs.to_lonlat_deg(qx + dx, qy + dy);
                    if !lon2.is_finite() || !lat2.is_finite() {
                        return None;
                    }
                    return Some((lon2 - lon_deg, lat2 - lat_deg));
                }
                return Some((dx, dy));
            }
        }
        None
    }

    fn vertical_offset_m(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let (qx, qy) = if let Some(ref crs) = self.interp_crs {
            crs.from_lonlat_deg(lon_deg, lat_deg)
        } else {
            (lon_deg, lat_deg)
        };
        if !qx.is_finite() || !qy.is_finite() {
            return None;
        }
        for (idx, sub) in self.subgrids.iter().enumerate() {
            if sub.parent_index.is_some() {
                continue;
            }
            if let Some(n) = self.sample_vertical_node(idx, qx, qy) {
                return Some(n);
            }
        }
        None
    }

    fn is_wgs84_to_local(&self) -> bool {
        self.wgs84_to_local
    }
}

fn parse_epsg_suffix(s: &str) -> Option<u16> {
    let trimmed = s.trim();
    let tail = trimmed
        .rsplit([':', '/'])
        .next()
        .unwrap_or(trimmed)
        .trim();
    tail.parse::<u16>().ok()
}

fn is_wgs84_like_crs_str(s: &str) -> bool {
    if let Some(code) = parse_epsg_suffix(s) {
        return code == 4326
            || code == 4979
            || crate::epsg_table::WGS84_LIKE_GCS.binary_search(&code).is_ok();
    }
    let up = s.to_ascii_uppercase();
    up.contains("WGS 84")
        || up.contains("WGS84")
        || up.contains("ETRS89")
        || up.contains("NAD83")
        || up.contains("GDA2020")
}

fn is_local_datum_crs_str(s: &str) -> bool {
    if let Some(code) = parse_epsg_suffix(s) {
        return matches!(
            code,
            4267 | 4277 | 27700 | 4289 | 28992 | 4149 | 4150 | 2056 | 21781 | 4283 | 4275 | 4230 | 4272
        );
    }
    false
}

fn detect_wgs84_to_local(dataset_metadata: &[(String, String)]) -> bool {
    let src = dataset_metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("source_crs"))
        .map(|(_, v)| v.as_str());
    let dst = dataset_metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("target_crs"))
        .map(|(_, v)| v.as_str());
    match (src, dst) {
        (Some(s), Some(d)) => is_wgs84_like_crs_str(s) && is_local_datum_crs_str(d),
        _ => false,
    }
}

fn detect_interp_crs(meta: &GtgIfdMeta) -> Option<CrsModel> {
    if let Some((_, interp_str)) = meta
        .dataset_metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("interpolation_crs"))
        && let Some(code) = parse_epsg_suffix(interp_str)
        && let Ok(model) = CrsModel::from_epsg(code)
        && !model.is_geographic()
    {
        return Some(model);
    }
    if meta.geo_keys.model_type == Some(1) {
        if let Some(pcs) = meta.geo_keys.projected_cs_type.filter(|&c| c != 32767)
            && let Ok(model) = CrsModel::from_epsg(pcs)
        {
            return Some(model);
        }
        if let Ok(model) = CrsModel::from_geo_keys(&meta.geo_keys)
            && !model.is_geographic()
        {
            return Some(model);
        }
    }
    None
}

fn geographic_0_360_flags(ifd: &IfdMeta) -> (bool, bool, f64) {
    let dx_abs = ifd.pixel_to_crs.a.abs();
    let (min_node_lon, _) = ifd.pixel_to_crs.forward(0.5, 0.5);
    let (end_node_lon, _) = ifd
        .pixel_to_crs
        .forward((ifd.width.saturating_sub(1)) as f64 + 0.5, 0.5);
    let axis_aligned =
        ifd.pixel_to_crs.b.abs() < 1e-12 && ifd.pixel_to_crs.d.abs() < 1e-12;
    let is_global_lon = axis_aligned && (ifd.width as f64) * dx_abs >= 360.0 - 1e-4;
    let lon_lo = min_node_lon.min(end_node_lon);
    let lon_hi = min_node_lon.max(end_node_lon);
    let uses_0_360 = axis_aligned
        && dx_abs <= 10.0
        && lon_lo >= -180.0 - 1e-4
        && lon_hi > 180.0 + 1e-4
        && lon_hi <= 360.0 + dx_abs + 1e-4;
    (is_global_lon, uses_0_360, min_node_lon)
}

/// Compute the `(subgrid_index, tx, ty)` tile coordinates of `gtg` that intersect the WGS84
/// bounding box `[min_lon, min_lat, max_lon, max_lat]` (including a 1-pixel bilinear margin).
pub fn required_gtg_tiles_for_bounds(
    gtg: &GtgIndex,
    bounds: [f64; 4],
    interp_crs: Option<&CrsModel>,
) -> Vec<(usize, u32, u32)> {
    let resolved_interp = interp_crs
        .cloned()
        .or_else(|| detect_interp_crs(&gtg.subgrids[0]));
    let [w, s, e, n] = bounds;
    let mut pts = Vec::with_capacity(9);
    for iy in 0..=2 {
        let lat = s + (n - s) * (iy as f64 / 2.0);
        for ix in 0..=2 {
            let lon = w + (e - w) * (ix as f64 / 2.0);
            pts.push((lon, lat));
        }
    }

    let mut out = Vec::new();
    for (s_idx, meta) in gtg.subgrids.iter().enumerate() {
        let ifd = &gtg.cog_index.ifds[meta.ifd_index];
        if ifd.width == 0 || ifd.height == 0 || ifd.tile_width == 0 || ifd.tile_height == 0 {
            continue;
        }
        let (is_global_lon, uses_0_360, min_node_lon) = geographic_0_360_flags(ifd);

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        for &(lon, lat) in &pts {
            let (qx, qy) = if let Some(ref crs) = resolved_interp {
                crs.from_lonlat_deg(lon, lat)
            } else if is_global_lon || uses_0_360 {
                (min_node_lon + (lon - min_node_lon).rem_euclid(360.0), lat)
            } else {
                (lon, lat)
            };
            if !qx.is_finite() || !qy.is_finite() {
                continue;
            }
            let (col, row) = ifd.crs_to_pixel.forward(qx, qy);
            let u = col - 0.5;
            let v = row - 0.5;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        if !min_u.is_finite() || !min_v.is_finite() {
            continue;
        }
        // Check overlap with subgrid domain [0..width-1, 0..height-1]
        let max_sub_u = (ifd.width - 1) as f64;
        let max_sub_v = (ifd.height - 1) as f64;
        if max_v < -1.0 || min_v > max_sub_v + 1.0 {
            continue;
        }
        if !is_global_lon && (max_u < -1.0 || min_u > max_sub_u + 1.0) {
            continue;
        }

        let r0 = (min_v.floor() as i64 - 1).clamp(0, ifd.height as i64 - 1) as u32;
        let r1 = (max_v.ceil() as i64 + 1).clamp(0, ifd.height as i64 - 1) as u32;
        let ty0 = r0 / ifd.tile_height;
        let ty1 = (r1 / ifd.tile_height).min(ifd.tiles_down.saturating_sub(1));

        if is_global_lon && (e - w).abs() >= 359.0 {
            for ty in ty0..=ty1 {
                for tx in 0..ifd.tiles_across {
                    out.push((s_idx, tx, ty));
                }
            }
        } else if is_global_lon && (max_u - min_u) > (ifd.width as f64) * 0.5 {
            // Bounds crossed the 0°/360° wrap seam! Collect the west-of-seam and east-of-seam tiles.
            let mut tx_set = Vec::new();
            for &(lon, lat) in &pts {
                let wx = min_node_lon + (lon - min_node_lon).rem_euclid(360.0);
                let (col, _) = ifd.crs_to_pixel.forward(wx, lat);
                let u = col - 0.5;
                let w_i = ifd.width as i64;
                let c0 = ((u.floor() as i64) - 1).rem_euclid(w_i) as u32;
                let c1 = ((u.ceil() as i64) + 1).rem_euclid(w_i) as u32;
                for c in [c0, c1] {
                    let tx = (c / ifd.tile_width).min(ifd.tiles_across.saturating_sub(1));
                    if !tx_set.contains(&tx) {
                        tx_set.push(tx);
                    }
                }
            }
            for ty in ty0..=ty1 {
                for &tx in &tx_set {
                    out.push((s_idx, tx, ty));
                }
            }
        } else {
            let c0 = (min_u.floor() as i64 - 1).clamp(0, ifd.width as i64 - 1) as u32;
            let c1 = (max_u.ceil() as i64 + 1).clamp(0, ifd.width as i64 - 1) as u32;
            let tx0 = c0 / ifd.tile_width;
            let tx1 = (c1 / ifd.tile_width).min(ifd.tiles_across.saturating_sub(1));
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    out.push((s_idx, tx, ty));
                }
            }
            if is_global_lon && (max_u.ceil() as i64 + 1) >= ifd.width as i64 {
                for ty in ty0..=ty1 {
                    if !out.contains(&(s_idx, 0, ty)) {
                        out.push((s_idx, 0, ty));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiff::{Compression, PlanarConfig, Predictor};

    fn make_ifd_and_meta(
        width: u32,
        height: u32,
        samples_per_pixel: u16,
        ox: f64,
        oy: f64,
        dx: f64,
        dy: f64,
        pixel_is_point: bool,
        descriptions: &[&str],
        units: &[&str],
        dataset_meta: &[(&str, &str)],
        band_major_samples: Vec<f64>,
    ) -> (IfdMeta, GtgIfdMeta, Vec<Option<Arc<[f64]>>>) {
        let sx = dx;
        let sy = -dy;
        let mut c = ox;
        let mut f = oy;
        if pixel_is_point {
            c -= 0.5 * sx;
            f -= 0.5 * sy;
        }
        let pixel_to_crs = Affine2D {
            a: sx,
            b: 0.0,
            c,
            d: 0.0,
            e: sy,
            f,
        };
        let crs_to_pixel = pixel_to_crs.invert().unwrap();
        let ifd = IfdMeta {
            width,
            height,
            tile_width: width,
            tile_height: height,
            tiles_across: 1,
            tiles_down: 1,
            sample_type: cogzilla_raster::SampleType::Float64,
            samples_per_pixel,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: vec![0].into_boxed_slice(),
            tile_byte_counts: vec![1].into_boxed_slice(),
        };
        let mut band_metadata = vec![Vec::new(); samples_per_pixel as usize];
        for (i, u) in units.iter().enumerate() {
            if !u.is_empty() && i < band_metadata.len() {
                band_metadata[i].push(("UNIT".into(), (*u).into()));
            }
        }
        let meta = GtgIfdMeta {
            ifd_index: 0,
            ifd_offset: 0,
            parent_index: None,
            children: Vec::new(),
            geo_keys: GeoKeys {
                model_type: Some(2),
                raster_type: Some(if pixel_is_point { 2 } else { 1 }),
                ..GeoKeys::default()
            },
            nodata: Some(-9999.0),
            nodata_f64: Some(-9999.0),
            scales: vec![1.0; samples_per_pixel as usize],
            offsets: vec![0.0; samples_per_pixel as usize],
            band_metadata,
            band_descriptions: descriptions.iter().map(|s| (*s).to_string()).collect(),
            dataset_metadata: dataset_meta
                .iter()
                .map(|(k, v)| ((*k).into(), (*v).into()))
                .collect(),
        };
        let tiles = vec![Some(Arc::<[f64]>::from(band_major_samples))];
        (ifd, meta, tiles)
    }

    #[test]
    fn gtg_pixel_is_point_bilinear_and_fixed_point_inverse_1e_12_rad() {
        // 5x5 geographic grid on [-100..-96] x [36..40] with dx=dy=1.0, PixelIsPoint.
        // Smooth nonlinear shift in arc-seconds:
        //   dlat(lon, lat) = 1.2 + 0.05*(lon + 98) + 0.02*(lat - 38) + 0.004*(lon+98)*(lat-38)
        //   dlon(lon, lat) = -1.8 + 0.03*(lon + 98) - 0.04*(lat - 38)
        // Note: bilinear interpolation on this bilinear function is exact!
        let w = 5u32;
        let h = 5u32;
        let mut lat_band = vec![0.0f64; (w * h) as usize];
        let mut lon_band = vec![0.0f64; (w * h) as usize];
        let shift_arcsec = |lon: f64, lat: f64| -> (f64, f64) {
            let x = lon + 98.0;
            let y = lat - 38.0;
            let dlat = 1.2 + 0.05 * x + 0.02 * y + 0.004 * x * y;
            let dlon = -1.8 + 0.03 * x - 0.04 * y;
            (dlon, dlat)
        };
        for row in 0..h {
            let lat = 40.0 - row as f64;
            for col in 0..w {
                let lon = -100.0 + col as f64;
                let (dlon, dlat) = shift_arcsec(lon, lat);
                let idx = (row * w + col) as usize;
                lat_band[idx] = dlat;
                lon_band[idx] = dlon;
            }
        }
        let mut samples = lat_band;
        samples.extend(lon_band);
        let (ifd, meta, tiles) = make_ifd_and_meta(
            w,
            h,
            2,
            -100.0,
            40.0,
            1.0,
            1.0,
            true,
            &["latitude_offset", "longitude_offset"],
            &["arc-second", "arc-second"],
            &[("TYPE", "HORIZONTAL_OFFSET")],
            samples,
        );
        let grid = GtgGrid {
            subgrids: vec![GtgSubgrid::new(&ifd, &meta, tiles)],
            wgs84_to_local: false,
            interp_crs: None,
        };

        // Test arbitrary off-node point (-97.37, 37.61) -> exact to < 1e-12 deg (< 0.0001 mm!)
        let (lon, lat) = (-97.37, 37.61);
        let (exp_dlon_as, exp_dlat_as) = shift_arcsec(lon, lat);
        let (dlon, dlat) = grid.shift_deg(lon, lat).unwrap();
        assert!(((dlon * 3600.0) - exp_dlon_as).abs() < 1e-11);
        assert!(((dlat * 3600.0) - exp_dlat_as).abs() < 1e-11);

        // Fixed-point inverse round-trip < 1e-12 rad (< 0.006 mm)
        let (w_lon, w_lat) = grid.datum_to_wgs84_deg(lon, lat).unwrap();
        let (rt_lon, rt_lat) = grid.wgs84_to_datum_deg(w_lon, w_lat).unwrap();
        let err_rad = (rt_lon - lon).abs().max((rt_lat - lat).abs()).to_radians();
        assert!(err_rad < 1e-12, "round-trip error {err_rad:e} rad >= 1e-12 rad");

        // Out-of-bounds must return None
        assert!(grid.shift_deg(-100.5, 38.0).is_none());
        assert!(grid.shift_deg(-98.0, 40.5).is_none());
    }

    #[test]
    fn gtg_child_subgrid_overrides_parent_and_falls_back_on_nodata() {
        // Parent 3x3 covering [-10, -8] x [50, 52], shift = (1.0 deg, 1.0 deg)
        let (p_ifd, mut p_meta, p_tiles) = make_ifd_and_meta(
            3,
            3,
            2,
            -10.0,
            52.0,
            1.0,
            1.0,
            true,
            &["latitude_offset", "longitude_offset"],
            &["degree", "degree"],
            &[("TYPE", "HORIZONTAL_OFFSET")],
            [vec![1.0; 9], vec![1.0; 9]].concat(),
        );
        p_meta.children = vec![1];

        // Child 3x3 covering [-9.5, -8.5] x [50.5, 51.5], shift = (2.5 deg, 2.5 deg),
        // with top-left corner pixel (0,0) = nodata (-9999.0).
        let mut c_lat = vec![2.5; 9];
        let mut c_lon = vec![2.5; 9];
        c_lat[0] = -9999.0;
        let mut c_samples = c_lat;
        c_samples.append(&mut c_lon);
        let (c_ifd, mut c_meta, c_tiles) = make_ifd_and_meta(
            3,
            3,
            2,
            -9.5,
            51.5,
            0.5,
            0.5,
            true,
            &["latitude_offset", "longitude_offset"],
            &["degree", "degree"],
            &[("TYPE", "HORIZONTAL_OFFSET")],
            c_samples,
        );
        c_meta.parent_index = Some(0);

        let grid = GtgGrid {
            subgrids: vec![
                GtgSubgrid::new(&p_ifd, &p_meta, p_tiles),
                GtgSubgrid::new(&c_ifd, &c_meta, c_tiles),
            ],
            wgs84_to_local: false,
            interp_crs: None,
        };

        // Inside valid child interior -> child value (2.5)
        assert_eq!(grid.shift_deg(-8.75, 50.75), Some((2.5, 2.5)));
        // Inside child's nodata cell -> gracefully falls back to parent (1.0)
        assert_eq!(grid.shift_deg(-9.4, 51.4), Some((1.0, 1.0)));
        // Outside child, inside parent -> parent (1.0)
        assert_eq!(grid.shift_deg(-9.8, 50.2), Some((1.0, 1.0)));
    }

    #[test]
    fn gtg_vertical_0_360_wraparound_interpolates_across_prime_meridian() {
        // 4x3 global grid covering lon = 0, 90, 180, 270 (dx = 90 deg, width*dx = 360)
        // and lat = 90, 0, -90 (dy = 90 deg), PixelIsPoint.
        // Values at row=1 (lat=0): [10.0, 20.0, 30.0, 40.0].
        // At lon = -45 deg (= 315 deg), halfway between col 3 (270 deg => 40.0) and col 0 (360/0 deg => 10.0),
        // bilinear result must be exact 25.0 m!
        let samples = vec![
            0.0, 0.0, 0.0, 0.0, // lat = +90
            10.0, 20.0, 30.0, 40.0, // lat = 0
            0.0, 0.0, 0.0, 0.0, // lat = -90
        ];
        let (ifd, meta, tiles) = make_ifd_and_meta(
            4,
            3,
            1,
            0.0,
            90.0,
            90.0,
            90.0,
            true,
            &["geoid_undulation"],
            &["metre"],
            &[("TYPE", "VERTICAL_OFFSET"), ("positive", "up")],
            samples,
        );
        let grid = GtgGrid {
            subgrids: vec![GtgSubgrid::new(&ifd, &meta, tiles)],
            wgs84_to_local: false,
            interp_crs: None,
        };
        let n_seam = grid.vertical_offset_m(-45.0, 0.0).unwrap();
        assert!((n_seam - 25.0).abs() < 1e-12, "seam wrap N={n_seam}");
        let n_315 = grid.vertical_offset_m(315.0, 0.0).unwrap();
        assert!((n_315 - 25.0).abs() < 1e-12, "315 deg N={n_315}");
        let n_0 = grid.vertical_offset_m(0.0, 0.0).unwrap();
        assert!((n_0 - 10.0).abs() < 1e-12, "0 deg N={n_0}");
    }

    #[test]
    fn gtg_west_positive_and_metre_units_normalize_cleanly() {
        // West-positive longitude_offset in arc-seconds: +3.6 arcsec west => -0.001 deg east.
        // South-positive? No, north-positive latitude_offset = +1.8 arcsec => +0.0005 deg.
        let samples = vec![1.8; 4].into_iter().chain(vec![3.6; 4]).collect();
        let (ifd, meta, tiles) = make_ifd_and_meta(
            2,
            2,
            2,
            -100.0,
            40.0,
            1.0,
            1.0,
            true,
            &["latitude_offset", "longitude_offset"],
            &["arc-second", "arc-second"],
            &[("positive", "west")],
            samples,
        );
        let grid = GtgGrid {
            subgrids: vec![GtgSubgrid::new(&ifd, &meta, tiles)],
            wgs84_to_local: false,
            interp_crs: None,
        };
        let (dlon, dlat) = grid.shift_deg(-99.5, 39.5).unwrap();
        assert!((dlon + 0.001).abs() < 1e-12, "west-positive dlon={dlon}");
        assert!((dlat - 0.0005).abs() < 1e-12, "dlat={dlat}");
    }
}
