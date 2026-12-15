//! Vertical datums for DEM outputs (`?vertical_datum=`, #789): geoid undulations and the
//! per-pixel height change between a dataset's vertical datum and the requested one.
//!
//! With `N` the geoid undulation, `h_ellipsoid = H_orthometric + N`, so moving a height from
//! datum `a` to datum `b` adds `N_a - N_b` (with `N = 0` for the ellipsoid). That holds only
//! when both undulations refer to the same ellipsoidal frame: EGM96 and EGM2008 refer to WGS84,
//! GEOID18 to NAD83(2011). Conversions across frames need a frame transformation this module
//! does not do, so they are refused.

use crate::TilerError;
use crate::shift_grid::{Blocks, GtgHeader, ShiftGridRegistry};
use bytes::Bytes;
use cogzilla_proj::GeoKeys;
use cogzilla_proj::grids::DatumCode;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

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

    /// The canonical `?vertical_datum=` name.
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

/// A locally available GTG file, kept whole in memory and sampled per request.
#[derive(Debug)]
struct LocalGtg {
    bytes: Vec<u8>,
    header: GtgHeader,
}

/// Geoid files loaded from `COGZILLA_PROJ_DATA`, keyed by datum.
#[derive(Debug, Default)]
pub(crate) struct GeoidRegistry {
    local: Mutex<HashMap<VerticalDatum, Arc<LocalGtg>>>,
}

/// The ellipsoidal reference frame heights relate to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EllipsoidFrame {
    /// WGS84 (and its realisations): the frame of EGM96 and EGM2008.
    Wgs84,
    /// NAD83(2011): the frame of GEOID18 / NAVD88.
    Nad83_2011,
}

/// How a dataset's heights are referenced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceHeights {
    pub datum: VerticalDatum,
    /// The frame of ellipsoidal heights (its horizontal datum's frame).
    pub frame: EllipsoidFrame,
    /// Metres per height unit.
    pub unit_m: f64,
}

fn refuse(msg: impl Into<String>) -> TilerError {
    TilerError::BadRequest(format!("vertical_datum: {}", msg.into()))
}

/// The vertical reference of a dataset's heights from its GeoKeys. A missing
/// `VerticalCSTypeGeoKey` means ellipsoidal heights; a present but unsupported one, or a
/// height unit other than metres or feet, is refused rather than guessed.
pub fn dataset_heights(gk: &GeoKeys) -> Result<SourceHeights, TilerError> {
    let horizontal = [gk.geographic_type, gk.projected_cs_type]
        .into_iter()
        .flatten()
        .find_map(|code| DatumCode::of_crs_epsg(u32::from(code)))
        .map(DatumCode::epsg);
    let mut frame = if horizontal == Some(1116) {
        EllipsoidFrame::Nad83_2011
    } else {
        EllipsoidFrame::Wgs84
    };
    let datum = match gk.vertical_type {
        None => VerticalDatum::Ellipsoid,
        // 3D geographic CRSs: ellipsoidal heights in that frame.
        Some(4979) => VerticalDatum::Ellipsoid,
        Some(6319) => {
            frame = EllipsoidFrame::Nad83_2011;
            VerticalDatum::Ellipsoid
        }
        Some(code) => VerticalDatum::from_vertical_epsg(code)
            .ok_or_else(|| refuse(format!("the dataset's vertical CRS (EPSG:{code}) is not one of EGM96 (5773), EGM2008 (3855), NAVD88 (5703), or ellipsoidal")))?,
    };
    let unit_m = vertical_unit_m(gk)?;
    Ok(SourceHeights {
        datum,
        frame,
        unit_m,
    })
}

pub(crate) fn vertical_unit_m(gk: &GeoKeys) -> Result<f64, TilerError> {
    Ok(match gk.vertical_units {
        None | Some(9001) => 1.0,
        Some(9002) => 0.3048,
        Some(9003) => 1200.0 / 3937.0,
        Some(other) => {
            return Err(refuse(format!(
                "unsupported vertical unit (EPSG:{other}); only metres and feet"
            )));
        }
    })
}

/// The ellipsoidal frame a datum's heights relate to; the ellipsoid itself takes `ellipsoid`.
fn frame_of(d: VerticalDatum, ellipsoid: EllipsoidFrame) -> EllipsoidFrame {
    match d {
        VerticalDatum::Egm96 | VerticalDatum::Egm2008 => EllipsoidFrame::Wgs84,
        VerticalDatum::Geoid18 => EllipsoidFrame::Nad83_2011,
        VerticalDatum::Ellipsoid => ellipsoid,
    }
}

impl ShiftGridRegistry {
    /// Geoid undulations of `datum` at `points` (lon/lat degrees), from `COGZILLA_PROJ_DATA`
    /// first, then (only when networked) from the trusted grid store. Memory stays bounded by
    /// the number of points whatever area they span. `400` when no grid is available.
    pub async fn geoid_undulations(
        &self,
        datum: VerticalDatum,
        points: &[(f64, f64)],
    ) -> Result<Vec<Option<f64>>, TilerError> {
        let Some(file) = datum.grid_name() else {
            return Ok(vec![Some(0.0); points.len()]);
        };
        if let Some(local) = self.local_geoid(datum, file)? {
            let mut plan = local.header.geoid_plan(points)?;
            let whole = Blocks::Whole(&local.bytes);
            for (off, len) in plan.blocks() {
                let b = whole
                    .get(off, len)
                    .ok_or_else(|| refuse(format!("geoid grid '{file}' is truncated")))?;
                plan.absorb(&local.header, off, b)?;
            }
            return Ok(plan.finish());
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if let Some(net) = &self.sources().network {
            return net.geoid_points(file, points).await;
        }
        Err(refuse(format!(
            "{datum} needs the geoid grid '{file}' in COGZILLA_PROJ_DATA or COGZILLA_PROJ_NETWORK=true"
        )))
    }

    fn local_geoid(
        &self,
        datum: VerticalDatum,
        file: &str,
    ) -> Result<Option<Arc<LocalGtg>>, TilerError> {
        if let Some(l) = self
            .vertical
            .local
            .lock()
            .ok()
            .and_then(|m| m.get(&datum).cloned())
        {
            return Ok(Some(l));
        }
        let Some(path) = self.sources().local_path(file) else {
            return Ok(None);
        };
        let bytes = std::fs::read(&path)
            .map_err(|e| refuse(format!("geoid grid '{}': {e}", path.display())))?;
        let header = GtgHeader::parse_whole(&bytes)?;
        let l = Arc::new(LocalGtg { bytes, header });
        if let Ok(mut m) = self.vertical.local.lock() {
            m.insert(datum, Arc::clone(&l));
        }
        Ok(Some(l))
    }

    /// Metres to add to each point's height to move it from `from` to `to`: `N_from - N_to`;
    /// `None` where a needed grid has no value, and `Ok(None)` when nothing changes. Refuses
    /// conversions between the WGS84 (EGM, WGS84 ellipsoid) and NAD83(2011) (GEOID18) frames.
    pub async fn vertical_shift(
        &self,
        from: SourceHeights,
        to: VerticalDatum,
        points: &[(f64, f64)],
    ) -> Result<Option<Vec<Option<f64>>>, TilerError> {
        if from.datum == to {
            return Ok(None);
        }
        let src = frame_of(from.datum, from.frame);
        if frame_of(to, src) != src {
            return Err(refuse(format!(
                "converting {} heights to {to} needs a WGS84 ↔ NAD83(2011) frame transformation, which is not supported",
                match from.datum {
                    VerticalDatum::Ellipsoid if src == EllipsoidFrame::Wgs84 =>
                        "WGS84 ellipsoidal".to_string(),
                    VerticalDatum::Ellipsoid => "NAD83(2011) ellipsoidal".to_string(),
                    d => d.to_string(),
                }
            )));
        }
        let n_from = self.geoid_undulations(from.datum, points).await?;
        let n_to = self.geoid_undulations(to, points).await?;
        Ok(Some(
            n_from
                .into_iter()
                .zip(n_to)
                .map(|(a, b)| Some(a? - b?))
                .collect(),
        ))
    }
}

/// An elevation output whose heights can be shifted in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElevationOutput {
    /// Terrarium-encoded PNG.
    Terrarium,
    /// Mapbox Terrain-RGB-encoded PNG.
    TerrainRgb,
    /// Terrain-RGB with a non-default origin or scale.
    TerrainRgbCustom(crate::TerrainRgbSpec),
    /// Planar little-endian `f32` samples (first plane is the elevation).
    RawF32,
    /// Planar little-endian `f64` samples.
    RawF64,
    /// A `.npy` array of `<f4` or `<f8` samples, `(bands, h, w)` or `(h, w)`.
    Npy,
}

/// How missing and invalid samples look in an output.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShiftOptions {
    /// The output's declared nodata value (numeric outputs).
    pub nodata: Option<f64>,
    /// The last plane of a multi-plane `.npy` is a validity mask (`return_mask`).
    pub mask_plane: bool,
    /// The terrain algorithm's `nodata_height`: opaque pixels encoding it are nodata.
    pub terrain_nodata: Option<f64>,
}

/// Add `delta(col, row)` (in output units) to every elevation of the first band of a `w`×`h`
/// output. Nodata stays nodata. A pixel without a delta becomes nodata in the output's own
/// terms: transparent or `nodata_height` in terrain PNGs, the declared nodata (else NaN) in
/// numeric outputs, with an NPY mask plane cleared too.
pub fn shift_elevation_output(
    data: Bytes,
    kind: ElevationOutput,
    w: usize,
    h: usize,
    opts: ShiftOptions,
    delta: &(dyn Fn(usize, usize) -> Option<f64> + Sync),
) -> Result<Bytes, TilerError> {
    let n = w * h;
    match kind {
        ElevationOutput::Terrarium
        | ElevationOutput::TerrainRgb
        | ElevationOutput::TerrainRgbCustom(_) => {
            let spec = match kind {
                ElevationOutput::TerrainRgbCustom(spec) => spec,
                _ => crate::TerrainRgbSpec::DEFAULT,
            };
            let encode = |v: f64| match kind {
                ElevationOutput::Terrarium => cogzilla_kernel::encode_terrarium_rgb(v as f32),
                _ => spec.encode_pixel(v),
            };
            let img = cogzilla_codec::decode_png_image(&data).map_err(|e| refuse(e.to_string()))?;
            let (iw, ih, ch) = (
                img.width as usize,
                img.height as usize,
                usize::from(img.channels),
            );
            if !matches!(ch, 3 | 4) || iw * ih * ch != img.pixels.len() {
                return Err(refuse("unexpected terrain PNG layout"));
            }
            let nodata_rgb = opts.terrain_nodata.filter(|v| v.is_finite()).map(encode);
            let mut px = img.pixels;
            for row in 0..ih {
                for col in 0..iw {
                    let p = &mut px[(row * iw + col) * ch..][..ch];
                    if (ch == 4 && p[3] == 0) || nodata_rgb.is_some_and(|nd| p[..3] == nd) {
                        continue;
                    }
                    let (r, g, b) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
                    let elev = match kind {
                        ElevationOutput::Terrarium => r * 256.0 + g + b / 256.0 - 32768.0,
                        _ => spec.baseval() + (r * 65536.0 + g * 256.0 + b) * spec.interval(),
                    };
                    match (delta(col * w / iw.max(1), row * h / ih.max(1)), nodata_rgb) {
                        (Some(d), _) => p[..3].copy_from_slice(&encode(elev + d)),
                        (None, _) if ch == 4 => p.copy_from_slice(&[0; 4]),
                        (None, Some(nd)) => p[..3].copy_from_slice(&nd),
                        // Opaque RGB with no nodata encoding: keeping the source height would
                        // mix datums in one tile.
                        (None, None) => {
                            return Err(refuse("the geoid grid does not cover the whole tile"));
                        }
                    }
                }
            }
            let color_type = if ch == 4 { 6 } else { 2 };
            let mut filtered = Vec::with_capacity(ih * (iw * ch + 1));
            for row in px.chunks_exact(iw * ch) {
                filtered.push(0);
                filtered.extend_from_slice(row);
            }
            Ok(cogzilla_kernel::png_fast::encode_filtered_png(
                iw as u32, ih as u32, color_type, &filtered,
            ))
        }
        ElevationOutput::RawF32 | ElevationOutput::RawF64 | ElevationOutput::Npy => {
            let (start, f64s, planes) = match kind {
                ElevationOutput::RawF32 => (0, false, 1),
                ElevationOutput::RawF64 => (0, true, 1),
                _ => npy_body(&data).ok_or_else(|| refuse("unsupported .npy layout"))?,
            };
            let size = if f64s { 8 } else { 4 };
            if data.len() < start + n * size {
                return Err(refuse("elevation output is shorter than the tile"));
            }
            // Nodata compares at the precision of the output plane.
            let is_nodata = |v: f64| {
                !v.is_finite()
                    || opts.nodata.is_some_and(|nd| {
                        if f64s {
                            v == nd
                        } else {
                            (v as f32) == (nd as f32)
                        }
                    })
            };
            let missing = opts.nodata.filter(|v| v.is_finite()).unwrap_or(f64::NAN);
            let mask_at = (opts.mask_plane && planes > 1).then(|| start + (planes - 1) * n * size);
            let mut out = data.to_vec();
            let read = |out: &[u8], at: usize| {
                if f64s {
                    f64::from_le_bytes(out[at..at + 8].try_into().unwrap_or_default())
                } else {
                    f64::from(f32::from_le_bytes(
                        out[at..at + 4].try_into().unwrap_or_default(),
                    ))
                }
            };
            let write = |out: &mut [u8], at: usize, v: f64| {
                if f64s {
                    out[at..at + 8].copy_from_slice(&v.to_le_bytes());
                } else {
                    out[at..at + 4].copy_from_slice(&(v as f32).to_le_bytes());
                }
            };
            for i in 0..n {
                let at = start + i * size;
                let v = read(&out, at);
                if is_nodata(v) {
                    continue;
                }
                match delta(i % w, i / w) {
                    Some(d) => write(&mut out, at, v + d),
                    None => {
                        write(&mut out, at, missing);
                        if let Some(m) = mask_at {
                            write(&mut out, m + i * size, 0.0);
                        }
                    }
                }
            }
            Ok(Bytes::from(out))
        }
    }
}

/// Data offset, `f64`-ness, and leading plane count of a little-endian float `.npy` array.
fn npy_body(data: &[u8]) -> Option<(usize, bool, usize)> {
    if !data.starts_with(b"\x93NUMPY") || data.len() < 10 {
        return None;
    }
    let (hlen, at) = match data[6] {
        1 => (usize::from(u16::from_le_bytes([data[8], data[9]])), 10),
        _ => (
            u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) as usize,
            12,
        ),
    };
    let header = std::str::from_utf8(data.get(at..at + hlen)?).ok()?;
    if header.contains("'fortran_order': True") {
        return None;
    }
    let f64s = if header.contains("'<f8'") {
        true
    } else if header.contains("'<f4'") {
        false
    } else {
        return None;
    };
    let shape = header
        .split("'shape':")
        .nth(1)?
        .split(')')
        .next()?
        .trim()
        .trim_start_matches('(');
    let dims: Vec<usize> = shape
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    let planes = if dims.len() == 3 { dims[0] } else { 1 };
    Some((at + hlen, f64s, planes))
}

#[cfg(test)]
mod tests;
