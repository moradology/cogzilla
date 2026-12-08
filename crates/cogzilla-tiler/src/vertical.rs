//! Vertical datums for DEM outputs (`?vertical_datum=`, #789): geoid undulation grids and the
//! per-pixel height change between a dataset's vertical datum and the requested one.
//!
//! With `N` the geoid undulation, `h_ellipsoid = H_orthometric + N`, so moving a height from
//! datum `a` to datum `b` adds `N_a - N_b` (with `N = 0` for the ellipsoid).

use crate::TilerError;
use crate::shift_grid::{Blocks, GtgHeader, LonLatBox, ShiftGridRegistry};
use bytes::Bytes;
use cogzilla_proj::{GeoidGrid, VerticalDatum};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A locally available GTG file, kept whole in memory and decoded per window.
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

/// Height change from a dataset's vertical datum to a requested one.
#[derive(Debug, Clone)]
pub struct VerticalShift {
    from: Option<Arc<GeoidGrid>>,
    to: Option<Arc<GeoidGrid>>,
}

impl VerticalShift {
    /// Metres to add to a height at `(lon, lat)`: `N_from - N_to`; `None` where a needed
    /// grid has no value.
    #[inline]
    pub fn delta(&self, lon: f64, lat: f64) -> Option<f64> {
        let n = |g: &Option<Arc<GeoidGrid>>| match g {
            Some(g) => g.undulation(lon, lat),
            None => Some(0.0),
        };
        Some(n(&self.from)? - n(&self.to)?)
    }
}

/// The vertical datum a dataset's heights are in: its `VerticalCSTypeGeoKey` when recognised,
/// else ellipsoidal.
pub fn dataset_vertical_datum(gk: &cogzilla_proj::GeoKeys) -> VerticalDatum {
    gk.vertical_type.and_then(VerticalDatum::from_vertical_epsg).unwrap_or(VerticalDatum::Ellipsoid)
}

impl ShiftGridRegistry {
    /// Geoid grid of `datum` over `bbox`: from `COGZILLA_PROJ_DATA` first, then (only when
    /// networked) from the trusted grid store. `400` when neither has it or it misses `bbox`.
    pub async fn geoid(&self, datum: VerticalDatum, bbox: LonLatBox) -> Result<Arc<GeoidGrid>, TilerError> {
        let Some(file) = datum.grid_name() else {
            return Err(TilerError::BadRequest("the ellipsoid has no geoid grid".into()));
        };
        let missing = || {
            TilerError::BadRequest(format!(
                "vertical_datum={datum} needs the geoid grid '{file}' in COGZILLA_PROJ_DATA or COGZILLA_PROJ_NETWORK=true"
            ))
        };
        let outside = || TilerError::BadRequest(format!("the {datum} geoid grid does not cover the requested area"));
        let local = self.vertical.local.lock().ok().and_then(|m| m.get(&datum).cloned());
        let local = match local {
            Some(l) => Some(l),
            None => match self.sources().local_path(file) {
                Some(path) => {
                    let bytes = std::fs::read(&path).map_err(|e| TilerError::BadRequest(format!("geoid grid '{}': {e}", path.display())))?;
                    let header = GtgHeader::parse_whole(&bytes)?;
                    let l = Arc::new(LocalGtg { bytes, header });
                    if let Ok(mut m) = self.vertical.local.lock() {
                        m.insert(datum, Arc::clone(&l));
                    }
                    Some(l)
                }
                None => None,
            },
        };
        if let Some(l) = local {
            return l.header.geoid(Some(bbox), &Blocks::Whole(&l.bytes))?.map(Arc::new).ok_or_else(outside);
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if let Some(net) = &self.sources().network {
            return net.geoid(file, bbox).await?.map(Arc::new).ok_or_else(outside);
        }
        Err(missing())
    }

    /// The shift from `from` heights to `to` heights over `bbox`, `None` when they are equal.
    pub async fn vertical_shift(
        &self,
        from: VerticalDatum,
        to: VerticalDatum,
        bbox: LonLatBox,
    ) -> Result<Option<VerticalShift>, TilerError> {
        if from == to {
            return Ok(None);
        }
        let from = match from {
            VerticalDatum::Ellipsoid => None,
            d => Some(self.geoid(d, bbox).await?),
        };
        let to = match to {
            VerticalDatum::Ellipsoid => None,
            d => Some(self.geoid(d, bbox).await?),
        };
        Ok(Some(VerticalShift { from, to }))
    }
}

/// An elevation output whose heights can be shifted in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElevationOutput {
    /// Terrarium-encoded PNG.
    Terrarium,
    /// Mapbox Terrain-RGB-encoded PNG.
    TerrainRgb,
    /// Planar little-endian `f32` samples (first plane is the elevation).
    RawF32,
    /// Planar little-endian `f64` samples.
    RawF64,
    /// A `.npy` array of `<f4` or `<f8` samples, `(bands, h, w)` or `(h, w)`.
    Npy,
}

/// Add `delta(col, row)` to every elevation of the first band of a `w`×`h` output. Samples
/// that are non-finite, equal to `nodata`, or fully transparent stay untouched; pixels
/// without a delta become nodata (NaN, or transparent for PNG).
pub fn shift_elevation_output(
    data: Bytes,
    kind: ElevationOutput,
    w: usize,
    h: usize,
    nodata: Option<f64>,
    delta: &(dyn Fn(usize, usize) -> Option<f64> + Sync),
) -> Result<Bytes, TilerError> {
    let n = w * h;
    let is_nodata = |v: f64| !v.is_finite() || nodata.is_some_and(|nd| v == nd || (v as f32) == (nd as f32));
    match kind {
        ElevationOutput::Terrarium | ElevationOutput::TerrainRgb => {
            let img = cogzilla_codec::decode_png_image(&data).map_err(|e| TilerError::BadRequest(format!("vertical_datum: {e}")))?;
            let (iw, ih, ch) = (img.width as usize, img.height as usize, usize::from(img.channels));
            if !matches!(ch, 3 | 4) || iw * ih * ch != img.pixels.len() {
                return Err(TilerError::BadRequest("vertical_datum: unexpected terrain PNG layout".into()));
            }
            let mut px = img.pixels;
            for row in 0..ih {
                for col in 0..iw {
                    let p = &mut px[(row * iw + col) * ch..][..ch];
                    if ch == 4 && p[3] == 0 {
                        continue;
                    }
                    let (r, g, b) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
                    let elev = match kind {
                        ElevationOutput::Terrarium => r * 256.0 + g + b / 256.0 - 32768.0,
                        _ => -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1,
                    };
                    match delta(col * w / iw.max(1), row * h / ih.max(1)) {
                        Some(d) => {
                            let rgb = match kind {
                                ElevationOutput::Terrarium => cogzilla_kernel::encode_terrarium_rgb((elev + d) as f32),
                                _ => cogzilla_kernel::encode_terrain_rgb((elev + d) as f32),
                            };
                            p[..3].copy_from_slice(&rgb);
                        }
                        None if ch == 4 => p.copy_from_slice(&[0; 4]),
                        None => {}
                    }
                }
            }
            let color_type = if ch == 4 { 6 } else { 2 };
            let mut filtered = Vec::with_capacity(ih * (iw * ch + 1));
            for row in px.chunks_exact(iw * ch) {
                filtered.push(0);
                filtered.extend_from_slice(row);
            }
            Ok(cogzilla_kernel::png_fast::encode_filtered_png(iw as u32, ih as u32, color_type, &filtered))
        }
        ElevationOutput::RawF32 | ElevationOutput::RawF64 | ElevationOutput::Npy => {
            let (start, f64s) = match kind {
                ElevationOutput::RawF32 => (0, false),
                ElevationOutput::RawF64 => (0, true),
                _ => npy_body(&data).ok_or_else(|| TilerError::BadRequest("vertical_datum: unsupported .npy layout".into()))?,
            };
            let size = if f64s { 8 } else { 4 };
            if data.len() < start + n * size {
                return Err(TilerError::BadRequest("vertical_datum: elevation output is shorter than the tile".into()));
            }
            let mut out = data.to_vec();
            for i in 0..n {
                let at = start + i * size;
                let v = if f64s {
                    f64::from_le_bytes(out[at..at + 8].try_into().unwrap_or_default())
                } else {
                    f64::from(f32::from_le_bytes(out[at..at + 4].try_into().unwrap_or_default()))
                };
                if is_nodata(v) {
                    continue;
                }
                let nv = delta(i % w, i / w).map_or(f64::NAN, |d| v + d);
                if f64s {
                    out[at..at + 8].copy_from_slice(&nv.to_le_bytes());
                } else {
                    out[at..at + 4].copy_from_slice(&(nv as f32).to_le_bytes());
                }
            }
            Ok(Bytes::from(out))
        }
    }
}

/// Data offset and `f64`-ness of a little-endian float `.npy` array.
fn npy_body(data: &[u8]) -> Option<(usize, bool)> {
    if !data.starts_with(b"\x93NUMPY") || data.len() < 10 {
        return None;
    }
    let (hlen, at) = match data[6] {
        1 => (usize::from(u16::from_le_bytes([data[8], data[9]])), 10),
        _ => (u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) as usize, 12),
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
    Some((at + hlen, f64s))
}

#[cfg(test)]
mod tests;
